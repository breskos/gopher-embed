package encoder

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/breskos/gopher-embed/internal/safetensors"
)

// linear is a dense layer y = x·wᵀ + b with weights [out, in], row-major
// as stored by PyTorch. The weights are either float32 (w) or int8 with one
// scale per output channel (q, scale; ENC-040, ADR-013).
type linear struct {
	out, in int
	w       []float32
	q       []int8
	scale   []float32
	b       []float32
}

// layer holds the weights of one transformer block.
type layer struct {
	qkv        linear // query, key and value fused: [3H, H]
	attnOut    linear // [H, H]
	up         linear // intermediate: [I, H]
	down       linear // output: [H, I]
	ln1G, ln1B []float32
	ln2G, ln2B []float32
}

type weights struct {
	// The word embedding table is float32 (word) or int8 with one scale per
	// token (wordQ, wordScale; ENC-041).
	word                []float32
	wordQ               []int8
	wordScale           []float32
	position, tokenType []float32
	embLnG, embLnB      []float32
	layers              []layer
	// mapped is set when the slices point into a memory-mapped model.gemb;
	// the mapping is released when the last copy of weights that
	// references it is unreachable.
	mapped *mapping
}

type mapping struct{ _ int }

// optionalTensors exist in real checkpoints but are not used for sentence
// embeddings.
func optional(name string) bool {
	return strings.HasPrefix(name, "pooler.") ||
		name == "embeddings.position_ids" || name == "embeddings.token_type_ids"
}

// loadWeights reads all tensors, checks names and shapes against the
// configuration, converts to float32 and rejects NaN and Inf (ENC-010,
// ENC-011).
func loadWeights(f *safetensors.File, c Config) (*weights, error) {
	// Checkpoints saved from task models prefix the encoder, e.g. "bert.".
	prefix := ""
	for _, p := range []string{"bert.", "roberta.", "model."} {
		if _, ok := f.Tensor(p + "embeddings.word_embeddings.weight"); ok {
			prefix = p
		}
	}
	type spec struct {
		dst   *[]float32
		shape []int
	}
	w := &weights{layers: make([]layer, c.Layers)}
	H, I := c.Hidden, c.Intermediate
	specs := map[string]spec{
		"embeddings.word_embeddings.weight":       {&w.word, []int{c.VocabSize, H}},
		"embeddings.position_embeddings.weight":   {&w.position, []int{c.MaxPositions, H}},
		"embeddings.token_type_embeddings.weight": {&w.tokenType, []int{c.TypeVocabSize, H}},
		"embeddings.LayerNorm.weight":             {&w.embLnG, []int{H}},
		"embeddings.LayerNorm.bias":               {&w.embLnB, []int{H}},
	}
	q := make([][]float32, c.Layers*6) // query/key/value weight and bias per layer
	type dense struct{ outW, outB, upW, upB, downW, downB []float32 }
	tmp := make([]dense, c.Layers)
	for i := range c.Layers {
		l := &w.layers[i]
		d := &tmp[i]
		p := fmt.Sprintf("encoder.layer.%d.", i)
		specs[p+"attention.self.query.weight"] = spec{&q[6*i+0], []int{H, H}}
		specs[p+"attention.self.key.weight"] = spec{&q[6*i+1], []int{H, H}}
		specs[p+"attention.self.value.weight"] = spec{&q[6*i+2], []int{H, H}}
		specs[p+"attention.self.query.bias"] = spec{&q[6*i+3], []int{H}}
		specs[p+"attention.self.key.bias"] = spec{&q[6*i+4], []int{H}}
		specs[p+"attention.self.value.bias"] = spec{&q[6*i+5], []int{H}}
		specs[p+"attention.output.dense.weight"] = spec{&d.outW, []int{H, H}}
		specs[p+"attention.output.dense.bias"] = spec{&d.outB, []int{H}}
		specs[p+"attention.output.LayerNorm.weight"] = spec{&l.ln1G, []int{H}}
		specs[p+"attention.output.LayerNorm.bias"] = spec{&l.ln1B, []int{H}}
		specs[p+"intermediate.dense.weight"] = spec{&d.upW, []int{I, H}}
		specs[p+"intermediate.dense.bias"] = spec{&d.upB, []int{I}}
		specs[p+"output.dense.weight"] = spec{&d.downW, []int{H, I}}
		specs[p+"output.dense.bias"] = spec{&d.downB, []int{H}}
		specs[p+"output.LayerNorm.weight"] = spec{&l.ln2G, []int{H}}
		specs[p+"output.LayerNorm.bias"] = spec{&l.ln2B, []int{H}}
	}

	var missing, extra, badShape []string
	present := map[string]bool{}
	for _, t := range f.Tensors() {
		name, ok := strings.CutPrefix(t.Name, prefix)
		if !ok {
			name = t.Name
		}
		present[name] = true
		s, known := specs[name]
		if !known {
			if !optional(name) {
				extra = append(extra, t.Name)
			}
			continue
		}
		if !equalShape(t.Shape, s.shape) {
			badShape = append(badShape, fmt.Sprintf("%s %v (want %v)", t.Name, t.Shape, s.shape))
			continue
		}
		data, _, err := f.Float32(t.Name)
		if err != nil {
			return nil, fmt.Errorf("%w: %v", ErrCorruptFile, err)
		}
		for _, x := range data {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return nil, fmt.Errorf("%w: tensor %s contains NaN or Inf", ErrCorruptFile, t.Name)
			}
		}
		*s.dst = data
	}
	for name := range specs {
		if !present[name] {
			missing = append(missing, prefix+name)
		}
	}
	sort.Strings(missing)
	sort.Strings(extra)
	var problems []string
	if len(missing) > 0 {
		problems = append(problems, "missing "+strings.Join(missing, ", "))
	}
	if len(extra) > 0 {
		problems = append(problems, "unexpected "+strings.Join(extra, ", "))
	}
	if len(badShape) > 0 {
		problems = append(problems, "wrong shape "+strings.Join(badShape, ", "))
	}
	if len(problems) > 0 {
		return nil, fmt.Errorf("%w: %s", ErrCorruptFile, strings.Join(problems, "; "))
	}

	// Fuse query, key and value so one matrix product computes all three.
	for i := range c.Layers {
		l := &w.layers[i]
		l.qkv = linear{out: 3 * H, in: H, w: make([]float32, 0, 3*H*H), b: make([]float32, 0, 3*H)}
		for k := range 3 {
			l.qkv.w = append(l.qkv.w, q[6*i+k]...)
			l.qkv.b = append(l.qkv.b, q[6*i+3+k]...)
		}
		d := tmp[i]
		l.attnOut = linear{out: H, in: H, w: d.outW, b: d.outB}
		l.up = linear{out: I, in: H, w: d.upW, b: d.upB}
		l.down = linear{out: H, in: I, w: d.downW, b: d.downB}
	}
	return w, nil
}

func equalShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
