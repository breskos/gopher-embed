// Package fileformat is the container shared by all binary files that
// gopher-embed writes: quantized models (ENC-012) and indexes (IDX-040).
// See docs/adr/007-file-container.md.
//
// Layout, all integers little-endian:
//
//	offset  size  field
//	0       4     magic "GEMB"
//	4       4     kind, e.g. "MODL" or "INDX"
//	8       4     format version of the kind (uint32)
//	12      4     flags, reserved, must be 0
//	16      8     payload length in bytes (uint64)
//	24      n     payload
//	24+n    4     CRC-32C (Castagnoli) of bytes [0, 24+n)
//
// The payload length is known before the payload is read, so a reader can
// reject a corrupted length before allocating (IDX-044, NFA-020).
package fileformat

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"runtime"
)

// Magic is the first four bytes of every gopher-embed file.
const Magic = "GEMB"

// HeaderSize is the size of the fixed header in bytes.
const HeaderSize = 24

// TrailerSize is the size of the checksum trailer in bytes.
const TrailerSize = 4

// Kind identifies the content of a file.
type Kind [4]byte

// Known kinds.
var (
	KindModel = Kind{'M', 'O', 'D', 'L'}
	KindIndex = Kind{'I', 'N', 'D', 'X'}
)

func (k Kind) String() string { return fmt.Sprintf("%q", string(k[:])) }

// Header is the fixed part at the start of a file.
type Header struct {
	Kind       Kind
	Version    uint32
	PayloadLen uint64
}

// Errors returned by Read and Writer. Callers match them with errors.Is.
var (
	ErrCorrupt      = errors.New("fileformat: corrupt file")
	ErrWrongKind    = errors.New("fileformat: wrong file kind")
	ErrTooLarge     = errors.New("fileformat: payload larger than allowed")
	ErrSizeMismatch = errors.New("fileformat: payload size does not match header")
)

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// Writer writes one file: header, payload and checksum. Create it with
// NewWriter, write exactly the announced number of payload bytes, then call
// Close.
type Writer struct {
	w       io.Writer
	crc     hash.Hash32
	want    uint64
	written uint64
	closed  bool
}

// NewWriter writes the header to w and returns a Writer for a payload of
// exactly payloadLen bytes.
func NewWriter(w io.Writer, kind Kind, version uint32, payloadLen uint64) (*Writer, error) {
	var h [HeaderSize]byte
	copy(h[0:4], Magic)
	copy(h[4:8], kind[:])
	binary.LittleEndian.PutUint32(h[8:12], version)
	binary.LittleEndian.PutUint32(h[12:16], 0)
	binary.LittleEndian.PutUint64(h[16:24], payloadLen)
	crc := crc32.New(castagnoli)
	crc.Write(h[:])
	if _, err := w.Write(h[:]); err != nil {
		return nil, err
	}
	return &Writer{w: w, crc: crc, want: payloadLen}, nil
}

// Write writes payload bytes. Writing more than announced is an error.
func (fw *Writer) Write(p []byte) (int, error) {
	if fw.closed {
		return 0, errors.New("fileformat: write after Close")
	}
	if uint64(len(p)) > fw.want-fw.written {
		return 0, fmt.Errorf("%w: more than %d bytes written", ErrSizeMismatch, fw.want)
	}
	n, err := fw.w.Write(p)
	fw.crc.Write(p[:n])
	fw.written += uint64(n)
	return n, err
}

// Close checks that the whole payload was written and writes the checksum.
// It does not close the underlying writer.
func (fw *Writer) Close() error {
	if fw.closed {
		return nil
	}
	fw.closed = true
	if fw.written != fw.want {
		return fmt.Errorf("%w: wrote %d of %d bytes", ErrSizeMismatch, fw.written, fw.want)
	}
	var t [TrailerSize]byte
	binary.LittleEndian.PutUint32(t[:], fw.crc.Sum32())
	_, err := fw.w.Write(t[:])
	return err
}

// Encode writes a complete file with the given payload to w.
func Encode(w io.Writer, kind Kind, version uint32, payload []byte) error {
	fw, err := NewWriter(w, kind, version, uint64(len(payload)))
	if err != nil {
		return err
	}
	if _, err := fw.Write(payload); err != nil {
		return err
	}
	return fw.Close()
}

// Decode reads a complete file from r. It checks magic, kind, reserved
// flags, the payload length against maxPayload and the checksum. The version
// is returned in the header and must be checked by the caller, which knows
// which versions it supports. Decode never panics on malformed input.
func Decode(r io.Reader, kind Kind, maxPayload uint64) (Header, []byte, error) {
	var h [HeaderSize]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return Header{}, nil, fmt.Errorf("%w: short header: %v", ErrCorrupt, err)
	}
	if string(h[0:4]) != Magic {
		return Header{}, nil, fmt.Errorf("%w: not a gopher-embed file", ErrCorrupt)
	}
	hdr := Header{
		Version:    binary.LittleEndian.Uint32(h[8:12]),
		PayloadLen: binary.LittleEndian.Uint64(h[16:24]),
	}
	copy(hdr.Kind[:], h[4:8])
	if hdr.Kind != kind {
		return hdr, nil, fmt.Errorf("%w: got %v, want %v", ErrWrongKind, hdr.Kind, kind)
	}
	if flags := binary.LittleEndian.Uint32(h[12:16]); flags != 0 {
		return hdr, nil, fmt.Errorf("%w: unknown flags %#x", ErrCorrupt, flags)
	}
	if hdr.PayloadLen > maxPayload || hdr.PayloadLen > uint64(maxInt) {
		return hdr, nil, fmt.Errorf("%w: %d bytes, limit %d", ErrTooLarge, hdr.PayloadLen, maxPayload)
	}

	crc := crc32.New(castagnoli)
	crc.Write(h[:])
	// Read in chunks so a lying length on a short stream does not allocate
	// the full announced size up front.
	payload, err := readN(io.TeeReader(r, crc), int(hdr.PayloadLen))
	if err != nil {
		return hdr, nil, fmt.Errorf("%w: short payload: %v", ErrCorrupt, err)
	}
	var t [TrailerSize]byte
	if _, err := io.ReadFull(r, t[:]); err != nil {
		return hdr, nil, fmt.Errorf("%w: missing checksum: %v", ErrCorrupt, err)
	}
	if got, want := crc.Sum32(), binary.LittleEndian.Uint32(t[:]); got != want {
		return hdr, nil, fmt.Errorf("%w: checksum mismatch", ErrCorrupt)
	}
	return hdr, payload, nil
}

const maxInt = int(^uint(0) >> 1)

// DecodeFile reads a complete file like Decode. Because the file size is
// known, the payload length in the header is checked against it first and
// the payload is read with a single allocation.
func DecodeFile(path string, kind Kind) (Header, []byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return Header{}, nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return Header{}, nil, err
	}
	payload := st.Size() - HeaderSize - TrailerSize
	if payload < 0 || payload > int64(maxInt) {
		return Header{}, nil, fmt.Errorf("%w: file size %d", ErrCorrupt, st.Size())
	}
	var h [HeaderSize]byte
	if _, err := io.ReadFull(f, h[:]); err != nil {
		return Header{}, nil, fmt.Errorf("%w: short header: %v", ErrCorrupt, err)
	}
	if got := binary.LittleEndian.Uint64(h[16:24]); got != uint64(payload) {
		return Header{}, nil, fmt.Errorf("%w: header says %d payload bytes, file has %d", ErrCorrupt, got, payload)
	}
	// The length is now known to be real; read the payload in one piece and
	// let Decode check magic, kind, flags and checksum.
	buf := make([]byte, st.Size())
	copy(buf, h[:])
	if _, err := io.ReadFull(f, buf[HeaderSize:]); err != nil {
		return Header{}, nil, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	return decodeBytes(buf, kind)
}

// decodeBytes is Decode for a complete file in memory, without copying the
// payload.
func decodeBytes(b []byte, kind Kind) (Header, []byte, error) {
	if len(b) < HeaderSize+TrailerSize {
		return Header{}, nil, fmt.Errorf("%w: file too short", ErrCorrupt)
	}
	if string(b[0:4]) != Magic {
		return Header{}, nil, fmt.Errorf("%w: not a gopher-embed file", ErrCorrupt)
	}
	hdr := Header{Version: binary.LittleEndian.Uint32(b[8:12]), PayloadLen: binary.LittleEndian.Uint64(b[16:24])}
	copy(hdr.Kind[:], b[4:8])
	if hdr.Kind != kind {
		return hdr, nil, fmt.Errorf("%w: got %v, want %v", ErrWrongKind, hdr.Kind, kind)
	}
	if flags := binary.LittleEndian.Uint32(b[12:16]); flags != 0 {
		return hdr, nil, fmt.Errorf("%w: unknown flags %#x", ErrCorrupt, flags)
	}
	if hdr.PayloadLen != uint64(len(b)-HeaderSize-TrailerSize) {
		return hdr, nil, fmt.Errorf("%w: payload length mismatch", ErrCorrupt)
	}
	end := len(b) - TrailerSize
	if got, want := crc32.Checksum(b[:end], castagnoli), binary.LittleEndian.Uint32(b[end:]); got != want {
		return hdr, nil, fmt.Errorf("%w: checksum mismatch", ErrCorrupt)
	}
	return hdr, b[HeaderSize:end], nil
}

func readN(r io.Reader, n int) ([]byte, error) {
	const chunk = 1 << 20
	buf := make([]byte, 0, min(n, chunk))
	for len(buf) < n {
		step := min(n-len(buf), chunk)
		if cap(buf)-len(buf) < step {
			nb := make([]byte, len(buf), min(n, 2*cap(buf)+step))
			copy(nb, buf)
			buf = nb
		}
		m, err := io.ReadFull(r, buf[len(buf):len(buf)+step])
		buf = buf[:len(buf)+m]
		if err != nil {
			return nil, err
		}
	}
	return buf, nil
}

// WriteFileAtomic writes a file so that a crash leaves either the previous
// file or the complete new one, never a partial file (IDX-041). It writes to
// a temporary file in the same directory, syncs it, and renames it over
// path. On error the temporary file is removed.
func WriteFileAtomic(path string, perm os.FileMode, write func(w io.Writer) error) (err error) {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	bw := bufio.NewWriterSize(tmp, 1<<16)
	if err = write(bw); err != nil {
		return err
	}
	if err = bw.Flush(); err != nil {
		return err
	}
	if err = tmp.Chmod(perm); err != nil && runtime.GOOS != "windows" {
		return err
	}
	if err = tmp.Sync(); err != nil {
		return err
	}
	if err = tmp.Close(); err != nil {
		return err
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return err
	}
	syncDir(dir)
	return nil
}

// syncDir makes the rename durable on systems that support syncing a
// directory. Errors are ignored: the rename itself already happened, and
// some systems (Windows) do not support it.
func syncDir(dir string) {
	if runtime.GOOS == "windows" {
		return
	}
	if d, err := os.Open(dir); err == nil {
		d.Sync()
		d.Close()
	}
}
