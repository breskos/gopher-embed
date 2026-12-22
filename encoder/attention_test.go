package encoder

import (
	"context"
	"math"
	"slices"
	"testing"
)

// plainAttention is the textbook formula in float64, one token pair at a
// time, as the reference for the blocked implementation.
func plainAttention(m *Model, qkv []float32, l *layer, off, L int) []float64 {
	H, heads := m.cfg.Hidden, m.cfg.Heads
	dh, span := H/heads, m.cfg.PositionBuckets
	rel := m.cfg.Architecture == DebertaV2
	at := func(tok, part, k int) float64 { return float64(qkv[(off+tok)*3*H+part*H+k]) }
	scale := 1 / math.Sqrt(float64(dh))
	if rel {
		scale = 1 / math.Sqrt(float64(3*dh))
	}
	out := make([]float64, L*H)
	p := make([]float64, L)
	for h := range heads {
		for i := range L {
			best := math.Inf(-1)
			for j := range L {
				var s float64
				for d := range dh {
					q, k := at(i, 0, h*dh+d), at(j, 1, h*dh+d)
					s += q * k
					if rel {
						pos := (h*2*span+relIndex(m.w.buckets, span, i, j))*dh + d
						s += q*float64(l.posK[pos]) + k*float64(l.posQ[pos])
					}
				}
				p[j] = s * scale
				best = max(best, p[j])
			}
			var sum float64
			for j := range p {
				p[j] = math.Exp(p[j] - best)
				sum += p[j]
			}
			for j := range p {
				for d := range dh {
					out[i*H+h*dh+d] += p[j] / sum * at(j, 2, h*dh+d)
				}
			}
		}
	}
	return out
}

// ENC-020, ENC-024: the blocked attention equals the formula for lengths
// around the block size, for several inputs at once, and is bit-identical
// for every worker count.
func TestAttentionMatchesFormula(t *testing.T) {
	for _, arch := range []Architecture{BERT, DebertaV2} {
		m := randomModel(arch, 48, 4, 1)
		l := &m.w.layers[0]
		H := m.cfg.Hidden
		var inputs []Input
		var offsets []int
		n := 0
		for _, L := range []int{1, 2, 5, attRows - 1, attRows, attRows + 1, 3*attRows + 2, 400} {
			inputs = append(inputs, randomInput(L))
			offsets = append(offsets, n)
			n += L
		}
		x := make([]float32, n*H)
		for i := range x {
			x[i] = m.w.word[i%len(m.w.word)]
		}
		qkv := make([]float32, n*3*H)
		l.qkv.apply(qkv, x, n, 1)
		var first []float32
		for _, workers := range []int{1, 2, 7, 64} {
			out := make([]float32, n*H)
			m.attention(&workspace{}, out, qkv, l, inputs, offsets, workers)
			if first == nil {
				first = out
			} else if !slices.Equal(first, out) {
				t.Errorf("%v: %d workers change the result", arch, workers)
			}
		}
		for i, in := range inputs {
			L := len(in.IDs)
			want := plainAttention(m, qkv, l, offsets[i], L)
			worst := 0.0
			for k, w := range want {
				worst = max(worst, math.Abs(w-float64(first[offsets[i]*H+k])))
			}
			if worst > 2e-5 {
				t.Errorf("%v, %d tokens: error %.2g", arch, L, worst)
			}
		}
	}
}

// ENC-020, ENC-023: long texts get the same embedding alone, in a batch and
// with a reused workspace, bit for bit.
func TestLongTextsIndependentOfBatch(t *testing.T) {
	for _, arch := range []Architecture{BERT, DebertaV2} {
		m := randomModel(arch, 48, 4, 2)
		inputs := []Input{randomInput(300), randomInput(3), randomInput(65), randomInput(512)}
		all, err := m.Embed(context.Background(), inputs)
		if err != nil {
			t.Fatal(err)
		}
		for i, in := range inputs {
			one, err := m.Embed(context.Background(), []Input{in})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(one[0], all[i]) {
				t.Errorf("%v: input %d differs alone and in a batch", arch, i)
			}
		}
	}
}
