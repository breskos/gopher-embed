package encoder

import (
	"context"
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/breskos/gopher-embed/internal/kernels"
)

type state struct {
	hidden  []float32 // [N, H], N = total tokens
	offsets []int     // first row of every input
	all     [][]float32
}

// workspace holds the buffers of one forward pass. Workspaces are reused
// through Model.spaces, so a model that embeds again and again allocates
// its working memory only once (NFA-013). A free list is used instead of
// sync.Pool, which empties itself on garbage collection.
type workspace struct {
	st                   state
	x, qkv, ctx, tmp, up []float32
	pos                  []int
	heads                []float32  // query, key and value per input and head
	att                  []attBlock // attention blocks of all inputs
	scores               []float32  // attention scores, attRows rows per worker
	acc                  []float64  // pooling sums
}

// grow returns s with length n, reusing its memory if it is large enough.
func grow[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	return s[:n]
}

// spaces is a bounded free list of workspaces.
type spaces struct {
	mu   sync.Mutex
	free []*workspace
}

func (m *Model) getWorkspace() *workspace {
	s := m.spaces
	s.mu.Lock()
	defer s.mu.Unlock()
	if n := len(s.free); n > 0 {
		w := s.free[n-1]
		s.free = s.free[:n-1]
		return w
	}
	return &workspace{}
}

// putWorkspace returns ws for reuse. At most one workspace per worker is
// kept, and very large ones (a batch far above the usual size) are dropped
// so that one outlier does not pin memory.
func (m *Model) putWorkspace(ws *workspace) {
	const maxKeep = 16 << 20 // floats, 64 MB
	if cap(ws.up) > maxKeep {
		return
	}
	ws.st = state{offsets: ws.st.offsets[:0]}
	s := m.spaces
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.free) < m.workerCount() {
		s.free = append(s.free, ws)
	}
}

// forward runs the transformer on packed inputs. The returned state lives
// in ws and is valid until ws is reused.
func (m *Model) forward(ctx context.Context, ws *workspace, inputs []Input, collect bool) (*state, error) {
	c := m.cfg
	H := c.Hidden
	n := 0
	offsets := grow(ws.st.offsets, len(inputs))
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
	ws.st = state{offsets: offsets}
	st := &ws.st
	if n == 0 {
		return st, nil
	}
	workers := m.workerCount()

	// Embeddings: (word + token type) + position, then LayerNorm, in the
	// order of the PyTorch implementation.
	ws.x = grow(ws.x, n*H)
	x := ws.x
	if err := m.embed(ws, x, inputs, offsets); err != nil {
		return nil, err
	}
	layerNorm(x, x, m.w.embLnG, m.w.embLnB, H, c.LayerNormEps)
	if collect {
		st.all = append(st.all, clone(x))
	}

	I := c.Intermediate
	ws.qkv, ws.ctx, ws.tmp, ws.up = grow(ws.qkv, n*3*H), grow(ws.ctx, n*H), grow(ws.tmp, n*H), grow(ws.up, n*I)
	qkv, ctxBuf, tmp, up := ws.qkv, ws.ctx, ws.tmp, ws.up
	for li := range c.Layers {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		l := &m.w.layers[li]
		l.qkv.apply(qkv, x, n, workers)
		m.attention(ws, ctxBuf, qkv, l, inputs, offsets, workers)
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

// embed writes the embeddings of all inputs to x before LayerNorm. BERT and
// XLM-R add (word + token type) + position, in the order of the PyTorch
// implementation; DeBERTa-v2 uses the word embedding alone.
func (m *Model) embed(ws *workspace, x []float32, inputs []Input, offsets []int) error {
	c := m.cfg
	H := c.Hidden
	deberta := c.Architecture == DebertaV2
	for i, in := range inputs {
		var pos []int
		if !deberta {
			ws.pos = m.positionIDs(ws.pos, in.IDs)
			pos = ws.pos
		}
		for t, id := range in.IDs {
			if id < 0 || id >= c.VocabSize {
				return fmt.Errorf("%w: input %d token %d has id %d outside the vocabulary", ErrInput, i, t, id)
			}
			row := x[(offsets[i]+t)*H : (offsets[i]+t+1)*H]
			if m.w.wordQ != nil {
				wq, s := m.w.wordQ[id*H:(id+1)*H], m.w.wordScale[id]
				for k := range row {
					row[k] = float32(wq[k]) * s
				}
			} else {
				copy(row, m.w.word[id*H:(id+1)*H])
			}
			if deberta {
				// No token types (type_vocab_size 0): type IDs of pairs are
				// ignored, like transformers does.
				continue
			}
			typ := 0
			if in.TypeIDs != nil {
				typ = in.TypeIDs[t]
			}
			if typ < 0 || typ >= c.TypeVocabSize {
				return fmt.Errorf("%w: input %d token %d has type id %d", ErrInput, i, t, typ)
			}
			te := m.w.tokenType[typ*H : (typ+1)*H]
			pe := m.w.position[pos[t]*H : (pos[t]+1)*H]
			for k := range row {
				row[k] = (row[k] + te[k]) + pe[k]
			}
		}
	}
	return nil
}

// positionIDs returns the position of every token in buf. BERT counts from
// 0. XLM-R counts non-padding tokens from padding_idx + 1 and gives padding
// tokens padding_idx (create_position_ids_from_input_ids).
func (m *Model) positionIDs(buf, ids []int) []int {
	pos := grow(buf, len(ids))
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
		kernels.GELU(x)
	case GELUTanh:
		kernels.GELUTanh(x)
	case ReLU:
		for i, v := range x {
			x[i] = max(v, 0)
		}
	}
}

// attRows is the number of query rows whose attention is computed together.
// A block needs attRows × tokens scores, so memory grows linearly with the
// text length.
const attRows = 32

// attBlock is a unit of attention work: rows [i0, i1) of one head.
type attBlock struct{ input, head, i0, i1 int }

// attention computes scaled dot-product attention for every input and head
// independently and writes the concatenated heads to out ([N, H]). qkv is
// [N, 3H] with query, key and value side by side.
//
// The heads are first copied into contiguous matrices (values transposed),
// so that scores (Q·Kᵀ) and results (P·V) are matrix products with the
// blocked kernels. Each block of query rows is computed by one goroutine
// with a fixed order of operations, so the result does not depend on
// scheduling.
//
// For DeBERTa-v2 the score of query i and key j adds the disentangled
// terms c2p (query · position key) and p2c (key · position query) of the
// bucketed distance i - j, and all three are scaled by 1/sqrt(3·dh)
// (scale_factor 3).
func (m *Model) attention(ws *workspace, out, qkv []float32, l *layer, inputs []Input, offsets []int, workers int) {
	H := m.cfg.Hidden
	heads := m.cfg.Heads
	dh := H / heads
	rel := m.cfg.Architecture == DebertaV2
	scale := float32(1 / math.Sqrt(float64(dh)))
	if rel {
		scale = float32(1 / math.Sqrt(float64(dh*3)))
	}
	maxL := 0
	blocks := ws.att[:0]
	for n, in := range inputs {
		L := len(in.IDs)
		maxL = max(maxL, L)
		for h := range heads {
			for i := 0; i < L; i += attRows {
				blocks = append(blocks, attBlock{n, h, i, min(i+attRows, L)})
			}
		}
	}
	ws.att = blocks

	ws.heads = grow(ws.heads, len(qkv))
	packed := ws.heads
	kernels.ParallelRows(len(inputs)*heads, workers, func(j0, j1 int) {
		for j := j0; j < j1; j++ {
			n, h := j/heads, j%heads
			L := len(inputs[n].IDs)
			q, k, v := headMatrices(packed, offsets[n], L, h, dh, H)
			for i := range L {
				row := qkv[(offsets[n]+i)*3*H : (offsets[n]+i+1)*3*H]
				copy(q[i*dh:(i+1)*dh], row[h*dh:])
				copy(k[i*dh:(i+1)*dh], row[H+h*dh:])
				for d, x := range row[2*H+h*dh : 2*H+(h+1)*dh] {
					v[d*L+i] = x
				}
			}
		}
	})

	workers = max(min(workers, len(blocks)), 1)
	size := attRows*maxL + attRows*dh // scores and results
	if rel {
		size += 4 * (maxL + attRows + 4) // position scores of four rows
	}
	ws.scores = grow(ws.scores, workers*size)
	run := func(w int, next *atomic.Int64) {
		scratch := ws.scores[w*size : (w+1)*size]
		for {
			j := int(next.Add(1) - 1)
			if j >= len(blocks) {
				return
			}
			b := blocks[j]
			L, rows := len(inputs[b.input].IDs), b.i1-b.i0
			q, k, v := headMatrices(packed, offsets[b.input], L, b.head, dh, H)
			q = q[b.i0*dh : b.i1*dh]
			scores, rest := scratch[:rows*L], scratch[attRows*maxL:]
			res, rest := rest[:rows*dh], rest[attRows*dh:]
			kernels.MatMulTransBSerial(scores, q, k, rows, L, dh)
			if rel {
				m.relativeScores(scores, rest, q, k, l, b, L, dh)
			}
			for i := range rows {
				kernels.Softmax(scores[i*L:(i+1)*L], scale)
			}
			kernels.MatMulTransBSerial(res, scores, v, rows, dh, L)
			for i := range rows {
				copy(out[(offsets[b.input]+b.i0+i)*H+b.head*dh:], res[i*dh:(i+1)*dh])
			}
		}
	}
	var next atomic.Int64
	if workers <= 1 {
		run(0, &next)
		return
	}
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			run(w, &next)
		}()
	}
	wg.Wait()
}

// headMatrices returns the query [L, dh], key [L, dh] and transposed value
// [dh, L] matrix of one head within packed, for an input of L tokens that
// starts at token off.
func headMatrices(packed []float32, off, L, head, dh, H int) (q, k, v []float32) {
	size := L * dh
	p := packed[off*3*H+head*3*size:][:3*size]
	return p[:size], p[size : 2*size], p[2*size:]
}

// relativeScores adds the c2p and p2c terms of DeBERTa-v2 to the scores of
// a block. The bucket index never decreases with the distance i - j, so
// four neighbouring rows need a contiguous range of position rows, at most
// three more than there are distances.
func (m *Model) relativeScores(scores, tmp, q, k []float32, l *layer, b attBlock, L, dh int) {
	table, span := m.w.buckets, m.cfg.PositionBuckets
	rows := b.i1 - b.i0
	size := 2 * span * dh
	posK, posQ := l.posK[b.head*size:(b.head+1)*size], l.posQ[b.head*size:(b.head+1)*size]
	for i := 0; i < rows; i += 4 { // c2p: query i · position key
		n := min(4, rows-i)
		lo := relIndex(table, span, b.i0+i, L-1)
		w := relIndex(table, span, b.i0+i+n-1, 0) + 1 - lo
		kernels.MatMulTransBSerial(tmp, q[i*dh:(i+n)*dh], posK[lo*dh:], n, w, dh)
		for r := range n {
			row, t := scores[(i+r)*L:(i+r+1)*L], tmp[r*w:(r+1)*w]
			for j := range row {
				row[j] += t[relIndex(table, span, b.i0+i+r, j)-lo]
			}
		}
	}
	for j := 0; j < L; j += 4 { // p2c: key j · position query
		n := min(4, L-j)
		lo := relIndex(table, span, b.i0, j+n-1)
		w := relIndex(table, span, b.i1-1, j) + 1 - lo
		kernels.MatMulTransBSerial(tmp, k[j*dh:(j+n)*dh], posQ[lo*dh:], n, w, dh)
		for r := range n {
			t := tmp[r*w : (r+1)*w]
			for i := range rows {
				scores[i*L+j+r] += t[relIndex(table, span, b.i0+i, j+r)-lo]
			}
		}
	}
}

// pool reduces the token states [off, off+L) to one vector in out and
// normalizes it if configured. acc is scratch space of length H.
func (m *Model) pool(out []float32, acc []float64, hidden []float32, off, L int) []float32 {
	H := m.cfg.Hidden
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
		clear(acc)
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
