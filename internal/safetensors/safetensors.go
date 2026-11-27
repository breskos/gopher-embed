// Package safetensors reads the safetensors format of Hugging Face
// (ENC-010) without third-party packages.
//
// Layout: an 8-byte little-endian header length N, N bytes of JSON mapping
// tensor names to {dtype, shape, data_offsets}, then the data buffer.
// Offsets are relative to the start of the data buffer.
//
// Tensors are read one at a time through io.ReaderAt, so loading a model
// needs memory for the converted float32 weights plus one tensor, not for
// the whole file twice. Malformed files produce errors, never panics
// (NFA-020); see FuzzRead.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
)

// ErrCorrupt reports a malformed file.
var ErrCorrupt = errors.New("safetensors: corrupt file")

// ErrUnsupported reports a data type that cannot be converted to float32.
var ErrUnsupported = errors.New("safetensors: unsupported")

// maxHeader limits the JSON header; real files have a few hundred KB.
const maxHeader = 100 << 20

// Tensor describes one tensor in the file.
type Tensor struct {
	Name  string
	DType string // F32, F16, BF16, I64, ...
	Shape []int
	begin int64 // absolute file offsets
	end   int64
}

// NumElements returns the product of the shape (1 for a scalar).
func (t Tensor) NumElements() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// File is an open safetensors file.
type File struct {
	r        io.ReaderAt
	closer   io.Closer
	tensors  map[string]Tensor
	Metadata map[string]string
}

var dtypeSize = map[string]int{
	"F64": 8, "F32": 4, "F16": 2, "BF16": 2,
	"I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}

// Open opens a safetensors file and parses its header.
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	sf, err := Read(f, st.Size())
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	sf.closer = f
	return sf, nil
}

// Read parses the header of a safetensors file of the given size.
func Read(r io.ReaderAt, size int64) (*File, error) {
	var lenBuf [8]byte
	if _, err := r.ReadAt(lenBuf[:], 0); err != nil {
		return nil, fmt.Errorf("%w: header length: %v", ErrCorrupt, err)
	}
	n := binary.LittleEndian.Uint64(lenBuf[:])
	if n > maxHeader || int64(n) > size-8 {
		return nil, fmt.Errorf("%w: header length %d", ErrCorrupt, n)
	}
	head := make([]byte, n)
	if _, err := r.ReadAt(head, 8); err != nil {
		return nil, fmt.Errorf("%w: header: %v", ErrCorrupt, err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(head, &raw); err != nil {
		return nil, fmt.Errorf("%w: header JSON: %v", ErrCorrupt, err)
	}
	dataStart := 8 + int64(n)
	dataLen := size - dataStart
	f := &File{r: r, tensors: make(map[string]Tensor, len(raw))}
	for name, msg := range raw {
		if name == "__metadata__" {
			if err := json.Unmarshal(msg, &f.Metadata); err != nil {
				return nil, fmt.Errorf("%w: metadata: %v", ErrCorrupt, err)
			}
			continue
		}
		var v struct {
			DType   string   `json:"dtype"`
			Shape   []int64  `json:"shape"`
			Offsets []uint64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(msg, &v); err != nil {
			return nil, fmt.Errorf("%w: tensor %q: %v", ErrCorrupt, name, err)
		}
		size, ok := dtypeSize[v.DType]
		if !ok {
			return nil, fmt.Errorf("%w: tensor %q has dtype %q", ErrUnsupported, name, v.DType)
		}
		if len(v.Offsets) != 2 || v.Offsets[0] > v.Offsets[1] || v.Offsets[1] > uint64(dataLen) {
			return nil, fmt.Errorf("%w: tensor %q has offsets %v outside %d data bytes", ErrCorrupt, name, v.Offsets, dataLen)
		}
		t := Tensor{Name: name, DType: v.DType, Shape: make([]int, len(v.Shape))}
		numel := uint64(1)
		for i, d := range v.Shape {
			if d < 0 || d > math.MaxInt32 {
				return nil, fmt.Errorf("%w: tensor %q has shape %v", ErrCorrupt, name, v.Shape)
			}
			t.Shape[i] = int(d)
			numel *= uint64(d)
			if numel > uint64(dataLen) {
				return nil, fmt.Errorf("%w: tensor %q is larger than the file", ErrCorrupt, name)
			}
		}
		if numel*uint64(size) != v.Offsets[1]-v.Offsets[0] {
			return nil, fmt.Errorf("%w: tensor %q: shape %v needs %d bytes, offsets give %d",
				ErrCorrupt, name, v.Shape, numel*uint64(size), v.Offsets[1]-v.Offsets[0])
		}
		t.begin = dataStart + int64(v.Offsets[0])
		t.end = dataStart + int64(v.Offsets[1])
		f.tensors[name] = t
	}
	// Tensors must not overlap.
	list := f.Tensors()
	sort.Slice(list, func(i, j int) bool { return list[i].begin < list[j].begin })
	for i := 1; i < len(list); i++ {
		if list[i].begin < list[i-1].end {
			return nil, fmt.Errorf("%w: tensors %q and %q overlap", ErrCorrupt, list[i-1].Name, list[i].Name)
		}
	}
	return f, nil
}

// Close closes the underlying file if the File was created by Open.
func (f *File) Close() error {
	if f.closer != nil {
		return f.closer.Close()
	}
	return nil
}

// Tensors returns all tensors sorted by name.
func (f *File) Tensors() []Tensor {
	out := make([]Tensor, 0, len(f.tensors))
	for _, t := range f.tensors {
		out = append(out, t)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// Tensor returns the description of a tensor.
func (f *File) Tensor(name string) (Tensor, bool) {
	t, ok := f.tensors[name]
	return t, ok
}

// Float32 reads a floating-point tensor and converts it to float32
// (ENC-010: F32, F16 and BF16; F64 is rounded).
func (f *File) Float32(name string) ([]float32, []int, error) {
	t, ok := f.tensors[name]
	if !ok {
		return nil, nil, fmt.Errorf("safetensors: no tensor %q", name)
	}
	raw := make([]byte, t.end-t.begin)
	if _, err := f.r.ReadAt(raw, t.begin); err != nil && !(errors.Is(err, io.EOF) && len(raw) == 0) {
		return nil, nil, fmt.Errorf("%w: reading %q: %v", ErrCorrupt, name, err)
	}
	n := t.NumElements()
	out := make([]float32, n)
	switch t.DType {
	case "F32":
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
	case "F16":
		for i := range out {
			out[i] = Float16ToFloat32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
	case "BF16":
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		}
	case "F64":
		for i := range out {
			out[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(raw[8*i:])))
		}
	default:
		return nil, nil, fmt.Errorf("%w: tensor %q has dtype %s, not a float", ErrUnsupported, name, t.DType)
	}
	return out, append([]int(nil), t.Shape...), nil
}

// Float16ToFloat32 converts an IEEE 754 half-precision value exactly.
func Float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1F
	frac := uint32(h) & 0x3FF
	switch {
	case exp == 0x1F: // Inf or NaN
		return math.Float32frombits(sign | 0xFF<<23 | frac<<13)
	case exp == 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal: normalize.
		e := uint32(127 - 15 + 1)
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3FF
		return math.Float32frombits(sign | e<<23 | frac<<13)
	default:
		return math.Float32frombits(sign | (exp+127-15)<<23 | frac<<13)
	}
}
