package index

import (
	"container/heap"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"sync"

	"github.com/breskos/gopher-embed/internal/kernels"
)

// HNSWOptions are the parameters of the approximate search (IDX-021, ADR-010).
type HNSWOptions struct {
	// M is the number of links per node on the upper layers; layer 0 keeps
	// 2·M. Default 16.
	M int
	// EfConstruction is the candidate list size while building. Default 200.
	EfConstruction int
	// EfSearch is the candidate list size while searching; it must be at
	// least the number of results wanted. Default 24 (see ADR-010).
	EfSearch int
	// Seed makes the layer assignment, and so the graph, reproducible
	// (ADR-002). Zero uses seed 1.
	Seed uint64
}

// hnswDefaults fills in the defaults of HNSWOptions and checks them.
func hnswDefaults(o HNSWOptions) (HNSWOptions, error) {
	if o.M == 0 {
		o.M = 16
	}
	if o.EfConstruction == 0 {
		o.EfConstruction = 200
	}
	if o.EfSearch == 0 {
		o.EfSearch = 24
	}
	if o.Seed == 0 {
		o.Seed = 1
	}
	if o.M < 2 || o.M > 256 {
		return o, fmt.Errorf("%w: HNSW M = %d, want 2..256", ErrInvalid, o.M)
	}
	if o.EfConstruction < o.M || o.EfSearch < 1 {
		return o, fmt.Errorf("%w: HNSW ef values too small", ErrInvalid)
	}
	return o, nil
}

// hnsw is a hierarchical navigable small world graph over unit vectors
// (Malkov and Yashunin, 2016). Nodes are numbered in insertion order; the
// graph is built sequentially, so the same input and seed give the same
// graph (IDX-042). It is not safe for concurrent writes; searches may run
// concurrently with each other.
type hnsw struct {
	opts  HNSWOptions
	dim   int
	vecs  []float32 // n × dim unit vectors
	level []int
	links [][][]int32 // node → layer → neighbours
	enter int         // entry node, -1 if empty
	top   int         // level of the entry node
	pcg   *rand.PCG   // state of the layer draws, saved with the graph
	rng   *rand.Rand
	mult  float64 // 1 / ln(M)
}

func newHNSW(dim int, opts HNSWOptions) (*hnsw, error) {
	o, err := hnswDefaults(opts)
	if err != nil {
		return nil, err
	}
	pcg := rand.NewPCG(o.Seed, 0x9e3779b97f4a7c15)
	return &hnsw{
		opts:  o,
		dim:   dim,
		enter: -1,
		pcg:   pcg,
		rng:   rand.New(pcg),
		mult:  1 / math.Log(float64(o.M)),
	}, nil
}

func (h *hnsw) len() int { return len(h.level) }

// vec returns node i's unit vector.
func (h *hnsw) vec(i int) []float32 { return h.vecs[i*h.dim : (i+1)*h.dim] }

// sim is the cosine similarity of a query (unit) and node i.
func (h *hnsw) sim(q []float32, i int) float32 { return kernels.Dot(q, h.vec(i)) }

// randomLevel draws the top layer of a new node (geometric, ADR-010).
func (h *hnsw) randomLevel() int {
	u := h.rng.Float64()
	for u == 0 {
		u = h.rng.Float64()
	}
	return int(math.Floor(-math.Log(u) * h.mult))
}

// add inserts a unit vector and returns its node number.
func (h *hnsw) add(unit []float32) int {
	id := h.len()
	h.vecs = append(h.vecs, unit...)
	lvl := h.randomLevel()
	h.level = append(h.level, lvl)
	h.links = append(h.links, make([][]int32, lvl+1))
	if h.enter < 0 {
		h.enter, h.top = id, lvl
		return id
	}
	cur := h.enter
	for l := h.top; l > lvl; l-- {
		cur = h.greedy(unit, cur, l)
	}
	ep := []candidate{{node: cur, sim: h.sim(unit, cur)}}
	for l := min(lvl, h.top); l >= 0; l-- {
		cands := h.searchLayer(unit, ep, h.opts.EfConstruction, l, nil)
		mmax := h.maxLinks(l)
		neigh := h.selectNeighbours(cands, h.opts.M, l)
		h.links[id][l] = toInt32(neigh)
		for _, nb := range neigh {
			h.connect(int(nb), id, l, mmax)
		}
		ep = cands
	}
	if lvl > h.top {
		h.enter, h.top = id, lvl
	}
	return id
}

// maxLinks is the link limit of a layer: 2·M on layer 0, M above.
func (h *hnsw) maxLinks(layer int) int {
	if layer == 0 {
		return 2 * h.opts.M
	}
	return h.opts.M
}

// connect adds the link from node a to node b on a layer and shrinks a's
// list to the limit with the same neighbour selection.
func (h *hnsw) connect(a, b, layer, limit int) {
	h.links[a][layer] = append(h.links[a][layer], int32(b))
	if len(h.links[a][layer]) <= limit {
		return
	}
	va := h.vec(a)
	cands := make([]candidate, 0, len(h.links[a][layer]))
	for _, nb := range h.links[a][layer] {
		cands = append(cands, candidate{node: int(nb), sim: h.sim(va, int(nb))})
	}
	sortCandidates(cands)
	h.links[a][layer] = toInt32(h.selectNeighbours(cands, limit, layer))
}

// selectNeighbours applies the heuristic of the paper: a candidate is kept
// only if it is more similar to the query than to every neighbour kept so
// far, which spreads the links over directions. cands must be sorted best
// first.
func (h *hnsw) selectNeighbours(cands []candidate, m, layer int) []int {
	out := make([]int, 0, m)
	for _, c := range cands {
		if len(out) >= m {
			break
		}
		good := true
		for _, o := range out {
			if kernels.Dot(h.vec(c.node), h.vec(o)) > c.sim {
				good = false
				break
			}
		}
		if good {
			out = append(out, c.node)
		}
	}
	// Fill up with the nearest rejected candidates, so sparse regions keep
	// enough links.
	for _, c := range cands {
		if len(out) >= m {
			break
		}
		if !containsInt(out, c.node) {
			out = append(out, c.node)
		}
	}
	return out
}

// greedy walks layer l from node cur to the most similar reachable node.
func (h *hnsw) greedy(q []float32, cur, l int) int {
	best := h.sim(q, cur)
	for {
		next := -1
		for _, nb := range h.links[cur][l] {
			if s := h.sim(q, int(nb)); s > best {
				best, next = s, int(nb)
			}
		}
		if next < 0 {
			return cur
		}
		cur = next
	}
}

// visited marks the nodes seen by one search without a map: a node is seen
// if its stamp equals the current epoch. Buffers are pooled, so concurrent
// searches on one graph each get their own.
type visited struct {
	stamp []uint32
	epoch uint32
}

var visitedPool = sync.Pool{New: func() any { return new(visited) }}

func (v *visited) reset(n int) {
	if len(v.stamp) < n {
		v.stamp = make([]uint32, n)
		v.epoch = 0
	}
	v.epoch++
	if v.epoch == 0 { // wrapped: clear the stamps
		clear(v.stamp)
		v.epoch = 1
	}
}

func (v *visited) seen(i int) bool { return v.stamp[i] == v.epoch }
func (v *visited) mark(i int)      { v.stamp[i] = v.epoch }

type candidate struct {
	node int
	sim  float32
}

// searchLayer is the beam search of the paper on one layer. It returns up
// to ef candidates, best first. If keep is non-nil, only nodes for which
// keep is true are returned, but the walk still passes through the others
// (filters and deletion marks, IDX-012).
func (h *hnsw) searchLayer(q []float32, ep []candidate, ef, layer int, keep func(int) bool) []candidate {
	vis := visitedPool.Get().(*visited)
	defer visitedPool.Put(vis)
	vis.reset(len(h.level))
	var frontier maxSim // best unexpanded candidate first
	var results minSim  // worst result on top
	for _, c := range ep {
		if vis.seen(c.node) {
			continue
		}
		vis.mark(c.node)
		heap.Push(&frontier, c)
		if keep == nil || keep(c.node) {
			heap.Push(&results, c)
		}
	}
	for results.Len() > ef {
		heap.Pop(&results)
	}
	for frontier.Len() > 0 {
		c := heap.Pop(&frontier).(candidate)
		if results.Len() >= ef && c.sim < results[0].sim {
			break
		}
		for _, nb := range h.links[c.node][layer] {
			n := int(nb)
			if vis.seen(n) {
				continue
			}
			vis.mark(n)
			s := h.sim(q, n)
			if results.Len() < ef || s > results[0].sim {
				heap.Push(&frontier, candidate{node: n, sim: s})
				if keep == nil || keep(n) {
					heap.Push(&results, candidate{node: n, sim: s})
					if results.Len() > ef {
						heap.Pop(&results)
					}
				}
			}
		}
	}
	out := make([]candidate, len(results))
	copy(out, results)
	sortCandidates(out)
	return out
}

// search returns the k most similar nodes to the unit vector q, best first.
// keep, if non-nil, decides which nodes may be returned.
func (h *hnsw) search(q []float32, k, ef int, keep func(int) bool) []candidate {
	if h.enter < 0 || k <= 0 {
		return nil
	}
	if ef < k {
		ef = k
	}
	cur := h.enter
	for l := h.top; l > 0; l-- {
		cur = h.greedy(q, cur, l)
	}
	cands := h.searchLayer(q, []candidate{{node: cur, sim: h.sim(q, cur)}}, ef, 0, keep)
	if len(cands) > k {
		cands = cands[:k]
	}
	return cands
}

// sortCandidates orders best first; ties go to the lower node number, so
// results are deterministic (ADR-002).
func sortCandidates(cs []candidate) {
	sort.Slice(cs, func(i, j int) bool { return lessCandidate(cs[i], cs[j]) })
}

func lessCandidate(a, b candidate) bool {
	if a.sim != b.sim {
		return a.sim > b.sim
	}
	return a.node < b.node
}

func containsInt(xs []int, x int) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func toInt32(xs []int) []int32 {
	out := make([]int32, len(xs))
	for i, x := range xs {
		out[i] = int32(x)
	}
	return out
}

// maxSim is a heap with the most similar candidate on top.
type maxSim []candidate

func (m maxSim) Len() int           { return len(m) }
func (m maxSim) Less(i, j int) bool { return lessCandidate(m[i], m[j]) }
func (m maxSim) Swap(i, j int)      { m[i], m[j] = m[j], m[i] }
func (m *maxSim) Push(x any)        { *m = append(*m, x.(candidate)) }
func (m *maxSim) Pop() any {
	old := *m
	x := old[len(old)-1]
	*m = old[:len(old)-1]
	return x
}

// minSim is a heap with the least similar candidate on top.
type minSim []candidate

func (m minSim) Len() int           { return len(m) }
func (m minSim) Less(i, j int) bool { return lessCandidate(m[j], m[i]) }
func (m minSim) Swap(i, j int)      { m[i], m[j] = m[j], m[i] }
func (m *minSim) Push(x any)        { *m = append(*m, x.(candidate)) }
func (m *minSim) Pop() any {
	old := *m
	x := old[len(old)-1]
	*m = old[:len(old)-1]
	return x
}
