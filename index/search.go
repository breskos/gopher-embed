package index

import (
	"container/heap"
	"fmt"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/breskos/gopher-embed/internal/kernels"
	"github.com/breskos/gopher-embed/vec"
)

// Query describes one search (IDX-011).
type Query struct {
	// Vector is the query embedding.
	Vector []float32
	// Namespaces to search; at least one. Namespaces that do not exist are
	// empty (IDX-003, IDX-004).
	Namespaces []string
	// K is the number of hits; required.
	K int
	// MinScore drops hits with a lower cosine similarity if UseMinScore is
	// set.
	MinScore    float32
	UseMinScore bool
	// Filter selects entries by metadata during the search, so K hits are
	// returned whenever K entries match (IDX-012). Nil matches all.
	Filter Filter
	// ModelID, if set, must equal the model ID of the index (LP-5).
	ModelID string
}

// Hit is one search result.
type Hit struct {
	ID        string
	Namespace string
	// Score is the cosine similarity in [-1, 1].
	Score float32
	Meta  Metadata
}

// rescoreFactor: with int8 storage and KeepFloat, this many times K
// candidates are rescored with float32 vectors.
const rescoreFactor = 4

// parallelMin is the number of entries from which one search is split
// across goroutines.
const parallelMin = 8192

type cand struct {
	score float32
	ns    int // index into the query's sorted namespace list
	pos   int
}

// better is the total order of hits: higher score first, then namespace,
// then ID (SEL-041 style tie-breaking, so results are deterministic).
func better(a, b cand, names []string, nss []*namespace) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	if a.ns != b.ns {
		return names[a.ns] < names[b.ns]
	}
	return nss[a.ns].ids[a.pos] < nss[b.ns].ids[b.pos]
}

// topK keeps the k best candidates in a min-heap (worst on top).
type topK struct {
	k     int
	c     []cand
	names []string
	nss   []*namespace
}

func (t *topK) Len() int           { return len(t.c) }
func (t *topK) Less(i, j int) bool { return better(t.c[j], t.c[i], t.names, t.nss) }
func (t *topK) Swap(i, j int)      { t.c[i], t.c[j] = t.c[j], t.c[i] }
func (t *topK) Push(x any)         { t.c = append(t.c, x.(cand)) }
func (t *topK) Pop() any {
	x := t.c[len(t.c)-1]
	t.c = t.c[:len(t.c)-1]
	return x
}

func (t *topK) offer(c cand) {
	if len(t.c) < t.k {
		heap.Push(t, c)
		return
	}
	if better(c, t.c[0], t.names, t.nss) {
		t.c[0] = c
		heap.Fix(t, 0)
	}
}

// Search returns the K most similar entries of the given namespaces,
// ordered by score, then namespace, then ID.
func (ix *Index) Search(q Query) ([]Hit, error) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return ix.search(q, runtime.GOMAXPROCS(0))
}

// SearchBatch runs several searches in parallel (IDX-013). The results have
// the order of the queries.
func (ix *Index) SearchBatch(qs []Query) ([][]Hit, error) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	out := make([][]Hit, len(qs))
	errs := make([]error, len(qs))
	var next atomic.Int64
	var wg sync.WaitGroup
	for range min(runtime.GOMAXPROCS(0), len(qs)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(qs) {
					return
				}
				out[i], errs[i] = ix.search(qs[i], 1)
			}
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("query %d: %w", i, err)
		}
	}
	return out, nil
}

func (ix *Index) search(q Query, workers int) ([]Hit, error) {
	if q.ModelID != "" {
		if err := ix.CheckModel(q.ModelID); err != nil {
			return nil, err
		}
	}
	if err := ix.checkVector(q.Vector); err != nil {
		return nil, err
	}
	if q.K <= 0 {
		return nil, fmt.Errorf("%w: K must be positive", ErrInvalid)
	}
	if len(q.Namespaces) == 0 {
		return nil, fmt.Errorf("%w: no namespace given", ErrInvalid)
	}
	names := append([]string(nil), q.Namespaces...)
	sort.Strings(names)
	names = compactStrings(names)
	nss := make([]*namespace, len(names))
	total := 0
	for i, name := range names {
		if n := ix.ns[name]; n != nil {
			nss[i] = n
			total += len(n.ids)
		} else {
			nss[i] = &namespace{}
		}
	}

	dim := ix.opts.Dim
	qn := vec.Norm(q.Vector)
	qInv := float32(0)
	if qn > 0 {
		qInv = 1 / qn
	}
	var qq vec.Int8
	if ix.opts.Storage == Int8 {
		unit := make([]float32, dim)
		for k, x := range q.Vector {
			unit[k] = x * qInv
		}
		qq = vec.QuantizeInt8(vec.Int8{}, unit)
	}
	keep := q.K
	rescore := ix.opts.Storage == Int8 && ix.opts.KeepFloat
	if rescore {
		keep = q.K * rescoreFactor
	}

	floatScore := func(n *namespace, i int) float32 {
		return kernels.Dot(q.Vector, n.vecs[i*dim:(i+1)*dim]) * qInv * n.invNorm[i]
	}
	score := func(n *namespace, i int) float32 {
		if ix.opts.Storage == Int8 {
			return float32(kernels.DotInt8(qq.Values, n.q[i*dim:(i+1)*dim])) * qq.Scale * n.scale[i]
		}
		return floatScore(n, i)
	}
	// scanGraph searches the HNSW graph of a namespace (IDX-021). Deleted
	// entries and filtered-out entries are skipped inside the graph search,
	// so the result still has up to keep candidates.
	scanGraph := func(t *topK, ns int) {
		n := nss[ns]
		qunit := make([]float32, dim)
		for k, x := range q.Vector {
			qunit[k] = x * qInv
		}
		live := func(i int) bool {
			return !n.deleted[i] && (q.Filter == nil || q.Filter.match(n.meta[i]))
		}
		for _, c := range n.graph.search(qunit, keep, n.graph.opts.EfSearch, live) {
			s := score(n, c.node)
			if q.UseMinScore && !rescore && s < q.MinScore {
				continue
			}
			t.offer(cand{score: s, ns: ns, pos: c.node})
		}
	}
	scan := func(t *topK, ns, from, to int) {
		n := nss[ns]
		if n.graph != nil {
			if from == 0 {
				scanGraph(t, ns)
			}
			return
		}
		for i := from; i < to; i++ {
			if n.deleted[i] || (q.Filter != nil && !q.Filter.match(n.meta[i])) {
				continue
			}
			s := score(n, i)
			if q.UseMinScore && !rescore && s < q.MinScore {
				continue
			}
			t.offer(cand{score: s, ns: ns, pos: i})
		}
	}

	// Split large searches into chunks; each chunk keeps its own top list,
	// and the merge uses the same total order, so the result does not
	// depend on the split.
	type chunk struct{ ns, from, to int }
	var chunks []chunk
	step := total
	if workers > 1 && total >= parallelMin {
		step = (total + workers - 1) / workers
	}
	step = max(step, 1)
	for ns, n := range nss {
		if n.graph != nil {
			chunks = append(chunks, chunk{ns, 0, len(n.ids)})
			continue
		}
		for from := 0; from < len(n.ids); from += step {
			chunks = append(chunks, chunk{ns, from, min(from+step, len(n.ids))})
		}
	}
	lists := make([]*topK, len(chunks))
	var wg sync.WaitGroup
	for c := range chunks {
		lists[c] = &topK{k: keep, names: names, nss: nss}
		if len(chunks) == 1 || workers <= 1 {
			scan(lists[c], chunks[c].ns, chunks[c].from, chunks[c].to)
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			scan(lists[c], chunks[c].ns, chunks[c].from, chunks[c].to)
		}()
	}
	wg.Wait()
	all := &topK{k: keep, names: names, nss: nss}
	for _, l := range lists {
		for _, c := range l.c {
			all.offer(c)
		}
	}
	res := all.c
	if rescore {
		for i := range res {
			res[i].score = floatScore(nss[res[i].ns], res[i].pos)
		}
	}
	sort.Slice(res, func(a, b int) bool { return better(res[a], res[b], names, nss) })
	hits := make([]Hit, 0, min(q.K, len(res)))
	for _, c := range res {
		if len(hits) == q.K {
			break
		}
		if q.UseMinScore && c.score < q.MinScore {
			continue
		}
		n := nss[c.ns]
		hits = append(hits, Hit{ID: n.ids[c.pos], Namespace: names[c.ns], Score: c.score, Meta: n.meta[c.pos].Clone()})
	}
	return hits, nil
}

func compactStrings(s []string) []string {
	out := s[:0]
	for i, x := range s {
		if i == 0 || x != s[i-1] {
			out = append(out, x)
		}
	}
	return out
}
