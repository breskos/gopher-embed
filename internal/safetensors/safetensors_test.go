package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
)

// build writes a safetensors file from tensors given as dtype, shape and raw
// data, in the given order.
func build(t testing.TB, header map[string]any, data []byte) []byte {
	t.Helper()
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint64(len(h)))
	buf.Write(h)
	buf.Write(data)
	return buf.Bytes()
}

func f32bytes(vs ...float32) []byte {
	b := make([]byte, 4*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

func TestReadAndConvert(t *testing.T) {
	data := append(f32bytes(1, -2.5, 3, 4), 0x00, 0x3C, 0x00, 0xC0, 0x80, 0x3F, 0x40, 0xC0) // f16 1, -2; bf16 1, -3
	file := build(t, map[string]any{
		"__metadata__": map[string]string{"format": "pt"},
		"a":            map[string]any{"dtype": "F32", "shape": []int{2, 2}, "data_offsets": []int{0, 16}},
		"h":            map[string]any{"dtype": "F16", "shape": []int{2}, "data_offsets": []int{16, 20}},
		"b":            map[string]any{"dtype": "BF16", "shape": []int{2}, "data_offsets": []int{20, 24}},
	}, data)
	f, err := Read(bytes.NewReader(file), int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	if f.Metadata["format"] != "pt" || len(f.Tensors()) != 3 {
		t.Errorf("metadata %v, %d tensors", f.Metadata, len(f.Tensors()))
	}
	check := func(name string, want ...float32) {
		got, shape, err := f.Float32(name)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) || len(shape) == 0 {
			t.Fatalf("%s: %v %v", name, got, shape)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("%s[%d] = %v, want %v", name, i, got[i], want[i])
			}
		}
	}
	check("a", 1, -2.5, 3, 4)
	check("h", 1, -2)
	check("b", 1, -3)
	if _, _, err := f.Float32("missing"); err == nil {
		t.Error("missing tensor read")
	}
	if tt, ok := f.Tensor("a"); !ok || tt.NumElements() != 4 {
		t.Errorf("Tensor(a) = %+v", tt)
	}
	if err := f.Close(); err != nil {
		t.Error(err)
	}
}

func TestFloat16(t *testing.T) {
	cases := map[uint16]float32{
		0x0000: 0, 0x3C00: 1, 0xC000: -2, 0x7BFF: 65504, 0x0001: 5.960464477539063e-08,
		0x0400: 6.103515625e-05, 0x3555: 0.333251953125,
	}
	for h, want := range cases {
		if got := Float16ToFloat32(h); got != want {
			t.Errorf("%#04x: got %v, want %v", h, got, want)
		}
	}
	if !math.IsInf(float64(Float16ToFloat32(0x7C00)), 1) || !math.IsNaN(float64(Float16ToFloat32(0x7E00))) {
		t.Error("Inf/NaN")
	}
	if math.Signbit(float64(Float16ToFloat32(0x8000))) != true {
		t.Error("negative zero")
	}
}

func TestReadErrors(t *testing.T) {
	ok := map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int{0, 8}}
	cases := map[string][]byte{
		"empty":         {},
		"short header":  {1, 0, 0, 0, 0, 0, 0, 0},
		"huge header":   {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f},
		"bad json":      build(t, nil, nil)[:9],
		"dtype":         build(t, map[string]any{"x": map[string]any{"dtype": "C64", "shape": []int{1}, "data_offsets": []int{0, 8}}}, make([]byte, 8)),
		"out of range":  build(t, map[string]any{"x": ok}, make([]byte, 4)),
		"size mismatch": build(t, map[string]any{"x": map[string]any{"dtype": "F32", "shape": []int{3}, "data_offsets": []int{0, 8}}}, make([]byte, 8)),
		"negative dim":  build(t, map[string]any{"x": map[string]any{"dtype": "F32", "shape": []int{-1}, "data_offsets": []int{0, 8}}}, make([]byte, 8)),
		"huge shape":    build(t, map[string]any{"x": map[string]any{"dtype": "F32", "shape": []int{1 << 30, 1 << 30}, "data_offsets": []int{0, 8}}}, make([]byte, 8)),
		"overlap": build(t, map[string]any{"x": ok, "y": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int{4, 12}}},
			make([]byte, 12)),
		"bad offsets":  build(t, map[string]any{"x": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int{8, 0}}}, make([]byte, 8)),
		"bad metadata": build(t, map[string]any{"__metadata__": []int{1}}, nil),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := Read(bytes.NewReader(data), int64(len(data)))
			if !errors.Is(err, ErrCorrupt) && !errors.Is(err, ErrUnsupported) {
				t.Errorf("err = %v", err)
			}
		})
	}
	// Integer tensors are listed but cannot be read as float.
	file := build(t, map[string]any{"ids": map[string]any{"dtype": "I64", "shape": []int{1}, "data_offsets": []int{0, 8}}}, make([]byte, 8))
	f, err := Read(bytes.NewReader(file), int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := f.Float32("ids"); !errors.Is(err, ErrUnsupported) {
		t.Errorf("I64 as float: %v", err)
	}
	if _, err := Open("does-not-exist"); err == nil {
		t.Error("Open of missing file succeeded")
	}
}

func TestOpenTinyModel(t *testing.T) {
	f, err := Open(testcorpus.TinyModelDir() + "/wordpiece/model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w, shape, err := f.Float32("embeddings.word_embeddings.weight")
	if err != nil {
		t.Fatal(err)
	}
	if len(shape) != 2 || shape[1] != 32 || len(w) != shape[0]*shape[1] {
		t.Errorf("shape %v, %d values", shape, len(w))
	}
}

// NFA-021: the parser never panics and never allocates more than the file
// can hold.
func FuzzRead(f *testing.F) {
	f.Add(build(f, map[string]any{"a": map[string]any{"dtype": "F16", "shape": []int{2}, "data_offsets": []int{0, 4}}}, make([]byte, 4)))
	f.Add([]byte{8, 0, 0, 0, 0, 0, 0, 0, '{', '}', ' ', ' ', ' ', ' ', ' ', ' '})
	f.Fuzz(func(t *testing.T, data []byte) {
		sf, err := Read(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			return
		}
		for _, tt := range sf.Tensors() {
			sf.Float32(tt.Name)
		}
	})
}
