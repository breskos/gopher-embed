package encoder

import (
	"fmt"
	"math"
	"runtime"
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
	// DeBERTa-v2: the layer-normed relative embeddings projected with the
	// query and key weights of this layer, [2·span, H] each, biases
	// included (derived at load time, see prepareRelative).
	posQ, posK []float32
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
	// DeBERTa-v2: relative embeddings [2·buckets, H], their LayerNorm, and
	// the bucket of every relative distance (derived).
	relEmb, relLnG, relLnB []float32
	buckets                []int32
	// Classification head, nil if the checkpoint has none: pooler [H, H]
	// and classifier [labels, H].
	pooler, classifier *linear
	// mapped is set when the slices point into a memory-mapped model.gemb;
	// the mapping is released when the last copy of weights that
	// references it is unreachable.
	mapped *mapping
}

type mapping struct{ _ int }

// optionalTensors exist in real checkpoints but are not used for sentence
// embeddings.
func optional(name string) bool {
	return strings.HasPrefix(name, "pooler.") || strings.HasPrefix(name, "classifier.") ||
		name == "embeddings.position_ids" || name == "embeddings.token_type_ids"
}

// loadWeights reads all tensors, checks names and shapes against the
// configuration, converts to float32 and rejects NaN and Inf (ENC-010,
// ENC-011).
func loadWeights(f *safetensors.File, c Config) (*weights, error) {
	// Checkpoints saved from task models prefix the encoder, e.g. "bert.".
	prefix := ""
	for _, p := range []string{"bert.", "roberta.", "deberta.", "model."} {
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
		"embeddings.word_embeddings.weight": {&w.word, []int{c.VocabSize, H}},
		"embeddings.LayerNorm.weight":       {&w.embLnG, []int{H}},
		"embeddings.LayerNorm.bias":         {&w.embLnB, []int{H}},
	}
	deberta := c.Architecture == DebertaV2
	// Attention projections are called query/key/value in BERT and
	// query_proj/key_proj/value_proj in DeBERTa.
	qkvSuffix := ""
	if deberta {
		qkvSuffix = "_proj"
		specs["encoder.rel_embeddings.weight"] = spec{&w.relEmb, []int{2 * c.PositionBuckets, H}}
		specs["encoder.LayerNorm.weight"] = spec{&w.relLnG, []int{H}}
		specs["encoder.LayerNorm.bias"] = spec{&w.relLnB, []int{H}}
	} else {
		specs["embeddings.position_embeddings.weight"] = spec{&w.position, []int{c.MaxPositions, H}}
		specs["embeddings.token_type_embeddings.weight"] = spec{&w.tokenType, []int{c.TypeVocabSize, H}}
	}
	// The classification head is optional (task checkpoints have it). It is
	// loaded for DeBERTa only; for BERT and XLM-R it is ignored as before.
	var head [4][]float32
	if _, ok := f.Tensor("classifier.weight"); ok && deberta {
		specs["pooler.dense.weight"] = spec{&head[0], []int{H, H}}
		specs["pooler.dense.bias"] = spec{&head[1], []int{H}}
		specs["classifier.weight"] = spec{&head[2], []int{c.NumLabels, H}}
		specs["classifier.bias"] = spec{&head[3], []int{c.NumLabels}}
	}
	// XLM-R sequence classification (RobertaClassificationHead, ADR-021):
	// dense and tanh on the first token, then out_proj. The dense layer is
	// stored in the pooler slot, out_proj in the classifier slot.
	if _, ok := f.Tensor("classifier.out_proj.weight"); ok && c.Architecture == XLMRoberta {
		specs["classifier.dense.weight"] = spec{&head[0], []int{H, H}}
		specs["classifier.dense.bias"] = spec{&head[1], []int{H}}
		specs["classifier.out_proj.weight"] = spec{&head[2], []int{c.NumLabels, H}}
		specs["classifier.out_proj.bias"] = spec{&head[3], []int{c.NumLabels}}
	}
	q := make([][]float32, c.Layers*6) // query/key/value weight and bias per layer
	type dense struct{ outW, outB, upW, upB, downW, downB []float32 }
	tmp := make([]dense, c.Layers)
	for i := range c.Layers {
		l := &w.layers[i]
		d := &tmp[i]
		p := fmt.Sprintf("encoder.layer.%d.", i)
		for k, name := range []string{"query", "key", "value"} {
			specs[p+"attention.self."+name+qkvSuffix+".weight"] = spec{&q[6*i+k], []int{H, H}}
			specs[p+"attention.self."+name+qkvSuffix+".bias"] = spec{&q[6*i+3+k], []int{H}}
		}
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
			if strings.HasPrefix(name, "pooler.") || strings.HasPrefix(name, "classifier.") {
				missing = append(missing, name)
			} else {
				missing = append(missing, prefix+name)
			}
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
	if head[2] != nil {
		w.pooler = &linear{out: H, in: H, w: head[0], b: head[1]}
		w.classifier = &linear{out: c.NumLabels, in: H, w: head[2], b: head[3]}
	}
	if deberta {
		w.prepareRelative(c, runtime.GOMAXPROCS(0))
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
