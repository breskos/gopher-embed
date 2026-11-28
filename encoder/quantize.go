package encoder

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"runtime"
	"unsafe"

	"github.com/breskos/gopher-embed/internal/fileformat"
)

// Quantization names used in model files and manifests.
const (
	Float32 = "float32"
	Int8    = "int8"
)

// GembFile is the file name of a model in the gopher-embed format.
const GembFile = "model.gemb"

// gembVersion is the payload version of KindModel files.
const gembVersion = 1

// Quantization returns "float32" or "int8".
func (m *Model) Quantization() string {
	if m.quant == "" {
		return Float32
	}
	return m.quant
}

// Quantize returns a copy of m whose linear layers and word embedding table
// are stored as int8 with one scale per output channel (per token for the
// embedding table). The arithmetic stays float32 (weight-only quantization,
// ENC-040, ENC-041, ADR-013). Position and token type embeddings, biases
// and LayerNorm parameters stay float32; they are small.
func (m *Model) Quantize() *Model {
	q := *m
	w := *m.w
	w.layers = make([]layer, len(m.w.layers))
	for i, l := range m.w.layers {
		l.qkv = quantizeLinear(l.qkv)
		l.attnOut = quantizeLinear(l.attnOut)
		l.up = quantizeLinear(l.up)
		l.down = quantizeLinear(l.down)
		w.layers[i] = l
	}
	if m.w.wordQ == nil {
		w.wordQ, w.wordScale = quantizeRows(m.w.word, m.cfg.VocabSize, m.cfg.Hidden)
		w.word = nil
	}
	if m.cfg.Architecture == DebertaV2 {
		// The position projections follow the quantized query and key
		// weights, as after Save and Load.
		w.prepareRelative(m.cfg, m.workerCount())
	}
	q.w = &w
	q.quant = Int8
	return &q
}

func quantizeLinear(l linear) linear {
	if l.q != nil {
		return l
	}
	l.q, l.scale = quantizeRows(l.w, l.out, l.in)
	l.w = nil
	return l
}

// quantizeRows quantizes every row of a rows×cols matrix symmetrically to
// [-127, 127] with its own scale.
func quantizeRows(w []float32, rows, cols int) ([]int8, []float32) {
	q := make([]int8, len(w))
	scale := make([]float32, rows)
	for r := range rows {
		row := w[r*cols : (r+1)*cols]
		var maxAbs float32
		for _, v := range row {
			maxAbs = max(maxAbs, float32(math.Abs(float64(v))))
		}
		if maxAbs == 0 {
			continue
		}
		scale[r] = maxAbs / 127
		inv := 127 / maxAbs
		for k, v := range row {
			q[r*cols+k] = int8(max(-127, min(127, math.Round(float64(v*inv)))))
		}
	}
	return q, scale
}

// gembMeta is the JSON header of a model.gemb payload.
type gembMeta struct {
	Format       int          `json:"format"`
	Config       Config       `json:"config"`
	Quantization string       `json:"quantization"`
	Tensors      []gembTensor `json:"tensors"`
}

type gembTensor struct {
	Name   string `json:"name"`
	DType  string `json:"dtype"` // "f32" or "i8"
	Len    int    `json:"len"`
	Offset int    `json:"offset"` // from the start of the data section
}

type tensorSource struct {
	name string
	f32  []float32
	i8   []int8
}

func (m *Model) tensorList() []tensorSource {
	w := m.w
	var ts []tensorSource
	add := func(name string, f []float32) { ts = append(ts, tensorSource{name: name, f32: f}) }
	addLinear := func(name string, l linear) {
		if l.q != nil {
			ts = append(ts, tensorSource{name: name + ".q", i8: l.q})
			add(name+".scale", l.scale)
		} else {
			add(name+".w", l.w)
		}
		add(name+".b", l.b)
	}
	if w.wordQ != nil {
		ts = append(ts, tensorSource{name: "embeddings.word.q", i8: w.wordQ})
		add("embeddings.word.scale", w.wordScale)
	} else {
		add("embeddings.word.w", w.word)
	}
	if m.cfg.Architecture == DebertaV2 {
		add("relative.embeddings", w.relEmb)
		add("relative.ln.g", w.relLnG)
		add("relative.ln.b", w.relLnB)
	} else {
		add("embeddings.position", w.position)
		add("embeddings.token_type", w.tokenType)
	}
	add("embeddings.ln.g", w.embLnG)
	add("embeddings.ln.b", w.embLnB)
	for i, l := range w.layers {
		p := fmt.Sprintf("layers.%d.", i)
		addLinear(p+"qkv", l.qkv)
		addLinear(p+"attn_out", l.attnOut)
		addLinear(p+"up", l.up)
		addLinear(p+"down", l.down)
		add(p+"ln1.g", l.ln1G)
		add(p+"ln1.b", l.ln1B)
		add(p+"ln2.g", l.ln2G)
		add(p+"ln2.b", l.ln2B)
	}
	if w.classifier != nil {
		addLinear("head.pooler", *w.pooler)
		addLinear("head.classifier", *w.classifier)
	}
	return ts
}

// Save writes the weights of m to path in the gopher-embed model format
// (ENC-012): a versioned container with a CRC-32C checksum
// (internal/fileformat), written atomically. The output is deterministic.
func (m *Model) Save(path string) error {
	ts := m.tensorList()
	meta := gembMeta{Format: gembVersion, Config: m.cfg, Quantization: m.Quantization()}
	off := 0
	for _, t := range ts {
		gt := gembTensor{Name: t.name, Offset: off}
		if t.i8 != nil {
			gt.DType, gt.Len = "i8", len(t.i8)
			off += len(t.i8)
		} else {
			gt.DType, gt.Len = "f32", len(t.f32)
			off += 4 * len(t.f32)
		}
		off = align8(off)
		meta.Tensors = append(meta.Tensors, gt)
	}
	head, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	dataStart := align8(4 + len(head))
	payload := make([]byte, dataStart+off)
	binary.LittleEndian.PutUint32(payload, uint32(len(head)))
	copy(payload[4:], head)
	for i, t := range ts {
		dst := payload[dataStart+meta.Tensors[i].Offset:]
		if t.i8 != nil {
			for k, v := range t.i8 {
				dst[k] = byte(v)
			}
		} else {
			for k, v := range t.f32 {
				binary.LittleEndian.PutUint32(dst[4*k:], math.Float32bits(v))
			}
		}
	}
	return fileformat.WriteFileAtomic(path, 0o644, func(w io.Writer) error {
		return fileformat.Encode(w, fileformat.KindModel, gembVersion, payload)
	})
}

func align8(n int) int { return (n + 7) &^ 7 }

// loadGemb reads model.gemb and checks it against the configuration from
// config.json. Tensors are views into the file contents, not copies: into
// the memory-mapped file (ENC-013) if mmap is set and possible, else into
// the buffer it was read into.
func loadGemb(path string, cfg Config, mmap bool) (w *weights, quant string, err error) {
	var hdr fileformat.Header
	var payload []byte
	var unmap func() error
	if mmap {
		hdr, payload, unmap, err = fileformat.MapFile(path, fileformat.KindModel)
	} else {
		hdr, payload, err = fileformat.DecodeFile(path, fileformat.KindModel)
	}
	if err != nil {
		return nil, "", fmt.Errorf("%w: %s: %v", ErrCorruptFile, filepath.Base(path), err)
	}
	if unmap != nil {
		defer func() {
			if err != nil {
				unmap()
			}
		}()
	}
	if hdr.Version != gembVersion {
		return nil, "", fmt.Errorf("%w: model format version %d (supported: %d)", ErrCorruptFile, hdr.Version, gembVersion)
	}
	if len(payload) < 4 {
		return nil, "", fmt.Errorf("%w: model payload too short", ErrCorruptFile)
	}
	n := int(binary.LittleEndian.Uint32(payload))
	if n > len(payload)-4 {
		return nil, "", fmt.Errorf("%w: model header length %d", ErrCorruptFile, n)
	}
	var meta gembMeta
	dec := json.NewDecoder(bytes.NewReader(payload[4 : 4+n]))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&meta); err != nil {
		return nil, "", fmt.Errorf("%w: model header: %v", ErrCorruptFile, err)
	}
	if meta.Config != cfg {
		return nil, "", fmt.Errorf("%w: %s was made for another config.json", ErrCorruptFile, filepath.Base(path))
	}
	if meta.Quantization != Float32 && meta.Quantization != Int8 {
		return nil, "", fmt.Errorf("%w: quantization %q", ErrUnsupportedArchitecture, meta.Quantization)
	}
	data := payload[align8(4+n):]
	byName := map[string]gembTensor{}
	for _, t := range meta.Tensors {
		byName[t.Name] = t
	}
	var problems []string
	f32 := func(name string, want int) []float32 {
		t, ok := byName[name]
		if !ok || t.DType != "f32" || t.Len != want || t.Offset < 0 || t.Offset+4*t.Len > len(data) {
			problems = append(problems, name)
			return nil
		}
		out := viewFloat32(data[t.Offset : t.Offset+4*t.Len])
		for _, v := range out {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				problems = append(problems, name+" (NaN/Inf)")
				return nil
			}
		}
		return out
	}
	i8 := func(name string, want int) []int8 {
		t, ok := byName[name]
		if !ok || t.DType != "i8" || t.Len != want || t.Offset < 0 || t.Offset+t.Len > len(data) {
			problems = append(problems, name)
			return nil
		}
		return viewInt8(data[t.Offset : t.Offset+t.Len])
	}
	linearOf := func(name string, out, in int) linear {
		l := linear{out: out, in: in}
		if _, ok := byName[name+".q"]; ok {
			l.q = i8(name+".q", out*in)
			l.scale = f32(name+".scale", out)
		} else {
			l.w = f32(name+".w", out*in)
		}
		l.b = f32(name+".b", out)
		return l
	}
	H, I := cfg.Hidden, cfg.Intermediate
	w = &weights{layers: make([]layer, cfg.Layers)}
	if _, ok := byName["embeddings.word.q"]; ok {
		w.wordQ = i8("embeddings.word.q", cfg.VocabSize*H)
		w.wordScale = f32("embeddings.word.scale", cfg.VocabSize)
	} else {
		w.word = f32("embeddings.word.w", cfg.VocabSize*H)
	}
	deberta := cfg.Architecture == DebertaV2
	if deberta {
		w.relEmb = f32("relative.embeddings", 2*cfg.PositionBuckets*H)
		w.relLnG = f32("relative.ln.g", H)
		w.relLnB = f32("relative.ln.b", H)
	} else {
		w.position = f32("embeddings.position", cfg.MaxPositions*H)
		w.tokenType = f32("embeddings.token_type", cfg.TypeVocabSize*H)
	}
	w.embLnG = f32("embeddings.ln.g", H)
	w.embLnB = f32("embeddings.ln.b", H)
	for i := range cfg.Layers {
		p := fmt.Sprintf("layers.%d.", i)
		w.layers[i] = layer{
			qkv:     linearOf(p+"qkv", 3*H, H),
			attnOut: linearOf(p+"attn_out", H, H),
			up:      linearOf(p+"up", I, H),
			down:    linearOf(p+"down", H, I),
			ln1G:    f32(p+"ln1.g", H),
			ln1B:    f32(p+"ln1.b", H),
			ln2G:    f32(p+"ln2.g", H),
			ln2B:    f32(p+"ln2.b", H),
		}
	}
	if _, ok := byName["head.classifier.b"]; ok {
		pooler, classifier := linearOf("head.pooler", H, H), linearOf("head.classifier", cfg.NumLabels, H)
		w.pooler, w.classifier = &pooler, &classifier
	}
	if len(problems) > 0 {
		return nil, "", fmt.Errorf("%w: model.gemb: missing or invalid tensors %v", ErrCorruptFile, problems)
	}
	if deberta {
		w.prepareRelative(cfg, runtime.GOMAXPROCS(0))
	}
	if unmap != nil {
		w.mapped = &mapping{}
		runtime.AddCleanup(w.mapped, func(f func() error) { f() }, unmap)
	}
	return w, meta.Quantization, nil
}

// littleEndian reports whether the host stores numbers little-endian, like
// the file format, so float32 tensors can be used in place.
var littleEndian = func() bool {
	x := uint16(1)
	return *(*byte)(unsafe.Pointer(&x)) == 1
}()

// viewFloat32 returns b as []float32 without copying if the host is
// little-endian and b is aligned, else a decoded copy.
func viewFloat32(b []byte) []float32 {
	n := len(b) / 4
	if n == 0 {
		return []float32{}
	}
	if littleEndian && uintptr(unsafe.Pointer(&b[0]))%4 == 0 {
		return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), n)
	}
	out := make([]float32, n)
	for k := range out {
		out[k] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*k:]))
	}
	return out
}

// viewInt8 returns b as []int8 without copying.
func viewInt8(b []byte) []int8 {
	if len(b) == 0 {
		return []int8{}
	}
	return unsafe.Slice((*int8)(unsafe.Pointer(&b[0])), len(b))
}
