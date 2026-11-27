package encoder

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/breskos/gopher-embed/internal/kernels"
)

type state struct {
	hidden  []float32 // [N, H], N = total tokens
	offsets []int     // first row of every input
	all     [][]float32
}

// forward runs the transformer on packed inputs.
func (m *Model) forward(ctx context.Context, inputs []Input, collect bool) (*state, error) {
	c := m.cfg
	H := c.Hidden
	n := 0
	offsets := make([]int, len(inputs))
	for i, in := range inputs {
		if len(in.IDs) == 0 {
			return nil, fmt.Errorf("%w: input %d has no tokens", ErrInput, i)
		}
		if len(in.IDs) > c.MaxInputTokens() {
			return nil, fmt.Errorf("%w: input %d has %d tokens, the model allows %d", ErrInput, i, len(in.IDs), c.MaxInputTokens())
		}
		if in.TypeIDs != nil && len(in.TypeIDs) != len(in.IDs) {
			return nil, fmt.Errorf("%w: input %d has %d type IDs for %d tokens", ErrInput, i, len(in.TypeIDs), len(in.IDs))
		}
		offsets[i] = n
		n += len(in.IDs)
	}
	st := &state{offsets: offsets}
	if n == 0 {
		return st, nil
	}
	workers := m.workerCount()

	// Embeddings: (word + token type) + position, then LayerNorm, in the
	// order of the PyTorch implementation.
	x := make([]float32, n*H)
	for i, in := range inputs {
		pos := m.positionIDs(in.IDs)
		for t, id := range in.IDs {
			if id < 0 || id >= c.VocabSize {
				return nil, fmt.Errorf("%w: input %d token %d has id %d outside the vocabulary", ErrInput, i, t, id)
			}
			typ := 0
			if in.TypeIDs != nil {
				typ = in.TypeIDs[t]
			}
			if typ < 0 || typ >= c.TypeVocabSize {
				return nil, fmt.Errorf("%w: input %d token %d has type id %d", ErrInput, i, t, typ)
			}
			row := x[(offsets[i]+t)*H : (offsets[i]+t+1)*H]
			te := m.w.tokenType[typ*H : (typ+1)*H]
			pe := m.w.position[pos[t]*H : (pos[t]+1)*H]
			if m.w.wordQ != nil {
				wq, s := m.w.wordQ[id*H:(id+1)*H], m.w.wordScale[id]
				for k := range row {
					row[k] = (float32(wq[k])*s + te[k]) + pe[k]
				}
			} else {
				we := m.w.word[id*H : (id+1)*H]
				for k := range row {
					row[k] = (we[k] + te[k]) + pe[k]
				}
			}
		}
	}
	layerNorm(x, x, m.w.embLnG, m.w.embLnB, H, c.LayerNormEps)
	if collect {
		st.all = append(st.all, clone(x))
	}

	I := c.Intermediate
	qkv := make([]float32, n*3*H)
	ctxBuf := make([]float32, n*H)
	tmp := make([]float32, n*H)
	up := make([]float32, n*I)
	for li := range c.Layers {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		l := &m.w.layers[li]
		l.qkv.apply(qkv, x, n, workers)
		m.attention(ctxBuf, qkv, inputs, offsets, workers)
		l.attnOut.apply(tmp, ctxBuf, n, workers)
		residualNorm(x, tmp, l.ln1G, l.ln1B, H, c.LayerNormEps, workers)

		l.up.apply(up, x, n, workers)
		kernels.ParallelRows(n, rowWorkers(n, workers), func(i0, i1 int) {
			activate(up[i0*I:i1*I], c.Activation)
		})
		l.down.apply(tmp, up, n, workers)
		residualNorm(x, tmp, l.ln2G, l.ln2B, H, c.LayerNormEps, workers)
		if collect {
			st.all = append(st.all, clone(x))
		}
	}
	st.hidden = x
	return st, nil
}

// positionIDs returns the position of every token. BERT counts from 0.
// XLM-R counts non-padding tokens from padding_idx + 1 and gives padding
// tokens padding_idx (create_position_ids_from_input_ids).
func (m *Model) positionIDs(ids []int) []int {
	pos := make([]int, len(ids))
	if m.cfg.Architecture != XLMRoberta {
		for i := range pos {
			pos[i] = i
		}
		return pos
	}
	pad := m.cfg.PadTokenID
	count := 0
	for i, id := range ids {
		if id != pad {
			count++
			pos[i] = count + pad
		} else {
			pos[i] = pad
		}
	}
	return pos
}

// apply computes y = x·wᵀ + b for n rows.
func (l *linear) apply(y, x []float32, n, workers int) {
	if l.q != nil {
		kernels.MatMulF32I8TransB(y, x, l.q, l.scale, n, l.out, l.in, workers)
	} else {
		kernels.MatMulTransB(y, x, l.w, n, l.out, l.in, workers)
	}
	kernels.ParallelRows(n, rowWorkers(n, workers), func(i0, i1 int) {
		for r := i0; r < i1; r++ {
			row := y[r*l.out : (r+1)*l.out]
			for k := range row {
				row[k] += l.b[k]
			}
		}
	})
}

// rowWorkers uses one goroutine for few rows, where starting goroutines
// costs more than it saves.
func rowWorkers(n, workers int) int {
	if n < 64 {
		return 1
	}
	return workers
}

// residualNorm computes x = LayerNorm(sub + x) row by row, in parallel.
func residualNorm(x, sub, g, b []float32, h int, eps float64, workers int) {
	n := len(x) / h
	kernels.ParallelRows(n, rowWorkers(n, workers), func(i0, i1 int) {
		s, d := sub[i0*h:i1*h], x[i0*h:i1*h]
		addInPlace(s, d)
		layerNorm(d, s, g, b, h, eps)
	})
}

func addInPlace(dst, src []float32) {
	for i := range dst {
		dst[i] += src[i]
	}
}

func clone(x []float32) []float32 { return append([]float32(nil), x...) }

// layerNorm normalizes every row of src to mean 0 and variance 1 (biased),
// then scales and shifts it. Sums are accumulated in float64.
func layerNorm(dst, src, g, b []float32, h int, eps float64) {
	for r := 0; r < len(src); r += h {
		row := src[r : r+h]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= float64(h)
		var variance float64
		for _, v := range row {
			d := float64(v) - mean
			variance += d * d
		}
		variance /= float64(h)
		inv := 1 / math.Sqrt(variance+eps)
		out := dst[r : r+h]
		for k, v := range row {
			out[k] = float32((float64(v)-mean)*inv)*g[k] + b[k]
		}
	}
}

func activate(x []float32, a Activation) {
	switch a {
	case GELU:
		for i, v := range x {
			f := float64(v)
			x[i] = float32(0.5 * f * (1 + math.Erf(f/math.Sqrt2)))
		}
	case GELUTanh:
		const c = 0.7978845608028654 // sqrt(2/pi)
		for i, v := range x {
			f := float64(v)
			x[i] = float32(0.5 * f * (1 + math.Tanh(c*(f+0.044715*f*f*f))))
		}
	case ReLU:
		for i, v := range x {
			x[i] = max(v, 0)
		}
	}
}

// attention computes scaled dot-product attention for every input and head
// independently and writes the concatenated heads to out ([N, H]). qkv is
// [N, 3H] with query, key and value side by side. Each (input, head) pair is
// computed by one goroutine, so the result does not depend on scheduling.
func (m *Model) attention(out, qkv []float32, inputs []Input, offsets []int, workers int) {
	H := m.cfg.Hidden
	heads := m.cfg.Heads
	dh := H / heads
	scale := float32(1 / math.Sqrt(float64(dh)))
	type job struct{ input, head int }
	jobs := make(chan job, len(inputs)*heads)
	for i := range inputs {
		for h := range heads {
			jobs <- job{i, h}
		}
	}
	close(jobs)
	var wg sync.WaitGroup
	for range min(workers, len(inputs)*heads) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var scores []float32
			for jb := range jobs {
				L := len(inputs[jb.input].IDs)
				o := offsets[jb.input]
				if cap(scores) < L {
					scores = make([]float32, L)
				}
				scores = scores[:L]
				qo, ko, vo := jb.head*dh, H+jb.head*dh, 2*H+jb.head*dh
				for i := range L {
					q := qkv[(o+i)*3*H+qo : (o+i)*3*H+qo+dh]
					maxS := float32(math.Inf(-1))
					for j := range L {
						k := qkv[(o+j)*3*H+ko : (o+j)*3*H+ko+dh]
						s := kernels.Dot(q, k) * scale
						scores[j] = s
						maxS = max(maxS, s)
					}
					var sum float64
					for j := range L {
						e := math.Exp(float64(scores[j] - maxS))
						scores[j] = float32(e)
						sum += e
					}
					inv := float32(1 / sum)
					dst := out[(o+i)*H+qo : (o+i)*H+qo+dh]
					clear(dst)
					for j := range L {
						p := scores[j] * inv
						v := qkv[(o+j)*3*H+vo : (o+j)*3*H+vo+dh]
						for d := range dst {
							dst[d] += p * v[d]
						}
					}
				}
			}
		}()
	}
	wg.Wait()
}

// pool reduces the token states [off, off+L) to one vector and normalizes it
// if configured.
func (m *Model) pool(hidden []float32, off, L int) []float32 {
	H := m.cfg.Hidden
	out := make([]float32, H)
	rows := hidden[off*H : (off+L)*H]
	switch m.pooling {
	case PoolCLS:
		copy(out, rows[:H])
	case PoolMax:
		copy(out, rows[:H])
		for t := 1; t < L; t++ {
			for k, v := range rows[t*H : (t+1)*H] {
				out[k] = max(out[k], v)
			}
		}
	default:
		acc := make([]float64, H)
		for t := range L {
			for k, v := range rows[t*H : (t+1)*H] {
				acc[k] += float64(v)
			}
		}
		div := float64(L)
		if m.pooling == PoolMeanSqrtLen {
			div = math.Sqrt(float64(L))
		}
		for k := range out {
			out[k] = float32(acc[k] / div)
		}
	}
	if m.normalize {
		var s float64
		for _, v := range out {
			s += float64(v) * float64(v)
		}
		// sentence-transformers' Normalize uses F.normalize with eps 1e-12.
		inv := 1 / math.Max(math.Sqrt(s), 1e-12)
		for k := range out {
			out[k] = float32(float64(out[k]) * inv)
		}
	}
	return out
}
