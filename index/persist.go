package index

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/breskos/gopher-embed/internal/fileformat"
)

// File format (IDX-040, ADR-014): the container of ADR-007 with kind INDX,
// version 1. The payload is a JSON header followed by the namespaces in
// name order and their entries in ID order, so equal contents give equal
// files (IDX-042). Deleted entries are never written.

// indexVersion is the format written now: version 2 stores columns and
// graphs (persist_v2.go). Version 1 files are still read.
const indexVersion = 2

// DirSuffix is the file name suffix of namespace files in a directory
// index.
const DirSuffix = ".gidx"

// maxIndexFile limits what Load reads (1 TiB): a corrupted length cannot
// make it allocate more than the file holds anyway.
const maxIndexFile = 1 << 40

type fileHeader struct {
	Format    int    `json:"format"`
	ModelID   string `json:"model_id"`
	Dim       int    `json:"dim"`
	Storage   string `json:"storage"`
	KeepFloat bool   `json:"keep_float,omitempty"`
	// Approximate settings (version 2; absent in older files).
	ApproximateFrom int         `json:"approximate_from,omitempty"`
	HNSW            HNSWOptions `json:"hnsw,omitempty"`
	Namespaces      []string    `json:"namespaces"`
}

// Save writes the whole index to one file atomically: a crash leaves the
// previous file (IDX-040, IDX-041).
func (ix *Index) Save(path string) error {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	names := make([]string, 0, len(ix.ns))
	for name := range ix.ns {
		names = append(names, name)
	}
	sort.Strings(names)
	payload, err := ix.encode(names)
	if err != nil {
		return err
	}
	return writeIndexFile(path, payload)
}

func writeIndexFile(path string, payload []byte) error {
	return fileformat.WriteFileAtomic(path, 0o644, func(w io.Writer) error {
		return fileformat.Encode(w, fileformat.KindIndex, indexVersion, payload)
	})
}

// SaveDir writes the index to a directory with one file per namespace
// (IDX-040). Only namespaces changed since the last SaveDir or LoadDir are
// written, each atomically; files of deleted or renamed namespaces are
// removed afterwards. A crash can leave the directory with some
// namespaces already new and others still old, but never a broken file.
func (ix *Index) SaveDir(dir string) error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	names := make([]string, 0, len(ix.ns))
	for name := range ix.ns {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		path := filepath.Join(dir, namespaceFile(name))
		if _, err := os.Stat(path); err == nil && !ix.ns[name].dirty {
			continue
		}
		payload, err := ix.encode([]string{name})
		if err != nil {
			return err
		}
		if err := writeIndexFile(path, payload); err != nil {
			return err
		}
		ix.ns[name].dirty = false
	}
	for name := range ix.removed {
		if _, live := ix.ns[name]; live {
			continue
		}
		if err := os.Remove(filepath.Join(dir, namespaceFile(name))); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		delete(ix.removed, name)
	}
	return nil
}

// namespaceFile encodes a namespace name as a file name that is valid on
// every file system.
func namespaceFile(name string) string { return hex.EncodeToString([]byte(name)) + DirSuffix }

// encode serializes the given namespaces.
func (ix *Index) encode(names []string) ([]byte, error) {
	h := fileHeader{Format: indexVersion, ModelID: ix.opts.ModelID, Dim: ix.opts.Dim,
		Storage: ix.opts.Storage.String(), KeepFloat: ix.opts.KeepFloat, Namespaces: names,
		ApproximateFrom: ix.opts.ApproximateFrom, HNSW: ix.opts.HNSW}
	head, err := json.Marshal(h)
	if err != nil {
		return nil, err
	}
	var w writer
	w.u32(uint32(len(head)))
	w.buf.Write(head)
	for _, name := range names {
		if err := ix.writeNamespaceV2(&w, ix.ns[name]); err != nil {
			return nil, err
		}
	}
	return w.buf.Bytes(), nil
}

type writer struct{ buf bytes.Buffer }

func (w *writer) u32(v uint32) { w.buf.Write(binary.LittleEndian.AppendUint32(nil, v)) }
func (w *writer) u64(v uint64) { w.buf.Write(binary.LittleEndian.AppendUint64(nil, v)) }
func (w *writer) str(s string) { w.u32(uint32(len(s))); w.buf.WriteString(s) }

func (w *writer) meta(m Metadata) {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	w.u32(uint32(len(keys)))
	for _, k := range keys {
		v := m[k]
		w.str(k)
		w.buf.WriteByte(byte(v.kind))
		switch v.kind {
		case KindString:
			w.str(v.s)
		case KindInt, KindTime, KindBool:
			w.u64(uint64(v.i))
		case KindFloat:
			w.u64(math.Float64bits(v.f))
		case KindTags:
			w.u32(uint32(len(v.tags)))
			for _, t := range v.tags {
				w.str(t)
			}
		}
	}
}

// LoadOptions check what is loaded.
type LoadOptions struct {
	// ModelID, if set, must equal the model ID in the file (IDX-044, LP-5).
	ModelID string
	// Map keeps the vectors in the mapped file instead of copying them to
	// the heap (IDX-040, ENC-013). Where the operating system does not map
	// files, or the data is not aligned, the vectors are copied. The
	// mapping is released when the index is garbage collected; the index
	// is read-only in those arrays until a change copies them.
	Map bool

	// mapped is set internally for payloads that live in a mapping.
	mapped bool
}

// Load reads an index written by Save. Format, version, checksum and model
// ID are checked; damaged files give ErrCorruptFile, never a panic
// (IDX-044).
func Load(path string, opts LoadOptions) (*Index, error) {
	ix, err := decodeFile(path, opts, nil)
	if err != nil {
		return nil, err
	}
	for _, n := range ix.ns {
		n.dirty = false
	}
	return ix, nil
}

// LoadDir reads an index written by SaveDir. All namespace files must
// belong to the same model, dimension and storage.
func LoadDir(dir string, opts LoadOptions) (*Index, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var ix *Index
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), DirSuffix) {
			continue
		}
		var err error
		if ix, err = decodeFile(filepath.Join(dir, e.Name()), opts, ix); err != nil {
			return nil, err
		}
	}
	if ix == nil {
		return nil, fmt.Errorf("%w: %s contains no index files", ErrCorruptFile, dir)
	}
	for _, n := range ix.ns {
		n.dirty = false
	}
	return ix, nil
}

func decodeFile(path string, opts LoadOptions, into *Index) (*Index, error) {
	var hdr fileformat.Header
	var payload []byte
	var unmap func() error
	var err error
	if opts.Map {
		hdr, payload, unmap, err = fileformat.MapFile(path, fileformat.KindIndex)
	} else {
		hdr, payload, err = fileformat.DecodeFile(path, fileformat.KindIndex)
	}
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		return nil, fmt.Errorf("%s: %w: %v", path, ErrCorruptFile, err)
	}
	opts.mapped = unmap != nil
	ix, err := decodePayload(hdr, payload, opts, into)
	if err != nil {
		if unmap != nil {
			unmap()
		}
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if unmap != nil {
		// The views into the mapping are only reachable through ix.
		runtime.AddCleanup(ix, func(release func() error) { release() }, unmap)
	}
	return ix, nil
}

// decode reads one index file from a stream.
func decode(r io.Reader, opts LoadOptions, into *Index) (*Index, error) {
	hdr, payload, err := fileformat.Decode(r, fileformat.KindIndex, maxIndexFile)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCorruptFile, err)
	}
	return decodePayload(hdr, payload, opts, into)
}

// decodePayload parses an index payload. If into is not nil, its
// namespaces are added to into, which must have the same options.
func decodePayload(hdr fileformat.Header, payload []byte, opts LoadOptions, into *Index) (*Index, error) {
	var err error
	if hdr.Version != 1 && hdr.Version != indexVersion {
		return nil, fmt.Errorf("%w: format version %d (supported: 1 and %d)", ErrCorruptFile, hdr.Version, indexVersion)
	}
	rd := &reader{b: payload}
	headLen := int(rd.u32())
	head := rd.bytes(headLen)
	if rd.err != nil {
		return nil, rd.err
	}
	var h fileHeader
	dec := json.NewDecoder(bytes.NewReader(head))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&h); err != nil {
		return nil, fmt.Errorf("%w: header: %v", ErrCorruptFile, err)
	}
	if uint32(h.Format) != hdr.Version {
		return nil, fmt.Errorf("%w: header format %d", ErrCorruptFile, h.Format)
	}
	if opts.ModelID != "" && opts.ModelID != h.ModelID {
		return nil, fmt.Errorf("%w: file has %q, expected %q", ErrModelMismatch, h.ModelID, opts.ModelID)
	}
	o := Options{ModelID: h.ModelID, Dim: h.Dim, KeepFloat: h.KeepFloat,
		ApproximateFrom: h.ApproximateFrom, HNSW: h.HNSW}
	switch h.Storage {
	case "float32":
	case "int8":
		o.Storage = Int8
	default:
		return nil, fmt.Errorf("%w: storage %q", ErrCorruptFile, h.Storage)
	}
	ix := into
	if ix == nil {
		if ix, err = New(o); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrCorruptFile, err)
		}
	} else if ix.opts.ModelID != o.ModelID || ix.opts.Dim != o.Dim || ix.opts.Storage != o.Storage || ix.opts.KeepFloat != o.KeepFloat {
		return nil, fmt.Errorf("%w: namespace files of different models or settings", ErrModelMismatch)
	}
	if hdr.Version == 2 {
		return ix, decodeNamespacesV2(rd, h.Namespaces, ix, opts)
	}
	dim := ix.opts.Dim
	vbuf := make([]float32, dim)
	for _, name := range h.Namespaces {
		if name == "" {
			return nil, fmt.Errorf("%w: empty namespace name", ErrCorruptFile)
		}
		if _, dup := ix.ns[name]; dup {
			return nil, fmt.Errorf("%w: namespace %q appears twice", ErrCorruptFile, name)
		}
		count := int(rd.u32())
		// Every entry needs at least 8 bytes; a larger count is corrupt.
		if rd.err != nil || count > rd.remaining()/8 {
			return nil, fmt.Errorf("%w: namespace %q has an implausible entry count", ErrCorruptFile, name)
		}
		n := ix.namespace(name, true)
		n.reserve(count, dim, ix.keepFloat(), ix.opts.Storage == Int8)
		prev := ""
		for k := range count {
			id := rd.str()
			if rd.err != nil {
				return nil, rd.err
			}
			if id == "" || (k > 0 && id <= prev) {
				return nil, fmt.Errorf("%w: IDs in namespace %q are empty or not sorted", ErrCorruptFile, name)
			}
			prev = id
			if ix.keepFloat() {
				if raw := rd.bytes(4 * dim); raw != nil {
					for j := range vbuf {
						vbuf[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*j:]))
					}
				}
				if err := ix.checkVector(vbuf); err != nil && rd.err == nil {
					return nil, fmt.Errorf("%w: entry %q: %v", ErrCorruptFile, id, err)
				}
			}
			var q []byte
			var scale float32
			if ix.opts.Storage == Int8 {
				q = rd.bytes(dim)
				scale = math.Float32frombits(rd.u32())
				if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || scale < 0 {
					return nil, fmt.Errorf("%w: entry %q has an invalid scale", ErrCorruptFile, id)
				}
			}
			meta := rd.meta()
			if rd.err != nil {
				return nil, rd.err
			}
			ix.addDecoded(n, id, vbuf, q, scale, meta)
		}
	}
	if rd.remaining() != 0 {
		return nil, fmt.Errorf("%w: %d bytes after the last namespace", ErrCorruptFile, rd.remaining())
	}
	return ix, nil
}

// reserve grows the slices of a namespace for count more entries.
func (n *namespace) reserve(count, dim int, floats, q bool) {
	grow := func(s []float32, k int) []float32 { return append(make([]float32, 0, len(s)+k), s...) }
	if floats {
		n.vecs = grow(n.vecs, count*dim)
	}
	if q {
		n.q = append(make([]int8, 0, len(n.q)+count*dim), n.q...)
		n.scale = grow(n.scale, count)
	}
	n.invNorm = grow(n.invNorm, count)
	n.ids = append(make([]string, 0, len(n.ids)+count), n.ids...)
	n.meta = append(make([]Metadata, 0, len(n.meta)+count), n.meta...)
	n.deleted = append(make([]bool, 0, len(n.deleted)+count), n.deleted...)
}

// addDecoded stores an entry exactly as read, without requantizing.
func (ix *Index) addDecoded(n *namespace, id string, v []float32, q []byte, scale float32, meta Metadata) {
	if ix.keepFloat() {
		n.vecs = append(n.vecs, v...)
		// The same computation as on insert, so scores are bit-identical
		// before and after saving.
		n.invNorm = append(n.invNorm, invNorm(v))
	} else {
		n.invNorm = append(n.invNorm, 0)
	}
	if q != nil {
		for _, b := range q {
			n.q = append(n.q, int8(b))
		}
		n.scale = append(n.scale, scale)
	}
	n.ids = append(n.ids, id)
	n.meta = append(n.meta, meta)
	n.deleted = append(n.deleted, false)
	n.pos[id] = len(n.ids) - 1
	n.live++
}

type reader struct {
	b   []byte
	off int
	err error
}

func (r *reader) remaining() int { return len(r.b) - r.off }

func (r *reader) fail(what string) {
	if r.err == nil {
		r.err = fmt.Errorf("%w: truncated %s at byte %d", ErrCorruptFile, what, r.off)
	}
}

func (r *reader) bytes(n int) []byte {
	if r.err != nil || n < 0 || n > r.remaining() {
		r.fail("data")
		return nil
	}
	b := r.b[r.off : r.off+n]
	r.off += n
	return b
}

func (r *reader) u32() uint32 {
	b := r.bytes(4)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint32(b)
}

func (r *reader) u64() uint64 {
	b := r.bytes(8)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint64(b)
}

func (r *reader) str() string { return string(r.bytes(int(r.u32()))) }

func (r *reader) meta() Metadata {
	n := int(r.u32())
	if r.err != nil || n > r.remaining()/5 {
		r.fail("metadata")
		return nil
	}
	if n == 0 {
		return nil
	}
	m := make(Metadata, n)
	for range n {
		k := r.str()
		kb := r.bytes(1)
		if r.err != nil {
			return nil
		}
		var v Value
		switch Kind(kb[0]) {
		case KindString:
			v = String(r.str())
		case KindInt:
			v = Int(int64(r.u64()))
		case KindTime:
			v = Value{kind: KindTime, i: int64(r.u64())}
		case KindBool:
			b := r.u64()
			if b > 1 {
				r.fail("bool")
			}
			v = Value{kind: KindBool, i: int64(b)}
		case KindFloat:
			v = Float(math.Float64frombits(r.u64()))
		case KindTags:
			c := int(r.u32())
			if r.err != nil || c > r.remaining()/4 {
				r.fail("tags")
				return nil
			}
			tags := make([]string, c)
			for i := range tags {
				tags[i] = r.str()
			}
			v = Tags(tags...)
		default:
			r.fail("metadata kind")
			return nil
		}
		if k == "" {
			r.fail("metadata name")
		}
		if _, dup := m[k]; dup {
			r.fail("duplicate metadata name")
		}
		m[k] = v
	}
	return m
}

// Open loads an index from a file written by Save or a directory written
// by SaveDir.
func Open(path string, opts LoadOptions) (*Index, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.IsDir() {
		return LoadDir(path, opts)
	}
	return Load(path, opts)
}
