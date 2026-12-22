package encoder

import (
	"context"
	"fmt"
	"math/rand/v2"
	"testing"
)

// randomModel builds a model of the given shape with seeded random weights.
// The speed of a forward pass depends on the shape alone, so benchmarks run
// without a downloaded model.
func randomModel(arch Architecture, hidden, heads, layers int) *Model {
	r := rand.New(rand.NewPCG(1, 2))
	vec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64()) * scale
		}
		return v
	}
	ones := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 1
		}
		return v
	}
	lin := func(out, in int) linear { return linear{out: out, in: in, w: vec(out*in, 0.05), b: vec(out, 0.05)} }
	H, I := hidden, 4*hidden
	c := Config{
		Architecture: arch, VocabSize: 1000, Hidden: H, Layers: layers, Heads: heads, Intermediate: I,
		LayerNormEps: 1e-12, MaxPositions: 512, TypeVocabSize: 2, Activation: GELU,
	}
	w := &weights{
		word: vec(c.VocabSize*H, 1), position: vec(c.MaxPositions*H, 0.1), tokenType: vec(2*H, 0.1),
		embLnG: ones(H), embLnB: make([]float32, H), layers: make([]layer, layers),
	}
	for i := range w.layers {
		w.layers[i] = layer{
			qkv: lin(3*H, H), attnOut: lin(H, H), up: lin(I, H), down: lin(H, I),
			ln1G: ones(H), ln1B: make([]float32, H), ln2G: ones(H), ln2B: make([]float32, H),
		}
	}
	if arch == DebertaV2 {
		c.TypeVocabSize = 0
		c.PositionBuckets, c.MaxRelative = 256, 512
		w.relEmb, w.relLnG, w.relLnB = vec(2*c.PositionBuckets*H, 1), ones(H), make([]float32, H)
		w.prepareRelative(c, 0)
	}
	return &Model{cfg: c, w: w, maxTokens: c.MaxPositions, normalize: true, spaces: &spaces{}}
}

func randomInput(tokens int) Input {
	r := rand.New(rand.NewPCG(3, uint64(tokens)))
	in := Input{IDs: make([]int, tokens)}
	for i := range in.IDs {
		in.IDs[i] = r.IntN(1000)
	}
	return in
}

// BenchmarkForward measures one text of 16, 128 and 512 tokens in the shape
// of multilingual-e5-small (12 layers, 384 dimensions), and 128 tokens in a
// DeBERTa-v2 shape (3 layers, 768 dimensions).
func BenchmarkForward(b *testing.B) {
	bert := randomModel(BERT, 384, 12, 12)
	deberta := randomModel(DebertaV2, 768, 12, 3)
	for _, c := range []struct {
		name string
		m    *Model
		toks []int
	}{{"bert", bert, []int{16, 128, 512}}, {"bert-int8", bert.Quantize(), []int{16, 128}}, {"deberta", deberta, []int{128, 512}}} {
		for _, workers := range []int{1, 0} {
			m := *c.m
			m.workers = workers
			m.spaces = &spaces{}
			cores := "1core"
			if workers == 0 {
				cores = "all"
			}
			for _, n := range c.toks {
				in := []Input{randomInput(n)}
				b.Run(fmt.Sprintf("%s/%d/%s", c.name, n, cores), func(b *testing.B) {
					for b.Loop() {
						if _, err := m.Embed(context.Background(), in); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
