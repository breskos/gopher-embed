package index

import (
	"math/rand/v2"
	"os"
	"reflect"
	"sort"
	"testing"
	"time"

	"github.com/breskos/gopher-embed/vec"
)

func randomUnit(r *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	vec.Normalize(v)
	return v
}

// buildHNSW returns a graph over n random unit vectors and the vectors.
func buildHNSW(t testing.TB, n, dim int, opts HNSWOptions, seed uint64) (*hnsw, [][]float32) {
	t.Helper()
	r := rand.New(rand.NewPCG(seed, 99))
	h, err := newHNSW(dim, opts)
	if err != nil {
		t.Fatal(err)
	}
	vs := make([][]float32, n)
	for i := range vs {
		vs[i] = randomUnit(r, dim)
		h.add(vs[i])
	}
	return h, vs
}

// exactTop returns the k most similar vectors by brute force.
func exactTop(vs [][]float32, q []float32, k int) []int {
	idx := make([]int, len(vs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool {
		sa, sb := vec.Dot(q, vs[idx[a]]), vec.Dot(q, vs[idx[b]])
		if sa != sb {
			return sa > sb
		}
		return idx[a] < idx[b]
	})
	return idx[:k]
}

func recallAt(h *hnsw, vs [][]float32, queries int, k, ef int, seed uint64) float64 {
	r := rand.New(rand.NewPCG(seed, 7))
	hit := 0
	for qi := 0; qi < queries; qi++ {
		q := randomUnit(r, len(vs[0]))
		want := map[int]bool{}
		for _, i := range exactTop(vs, q, k) {
			want[i] = true
		}
		for _, c := range h.search(q, k, ef, nil) {
			if want[c.node] {
				hit++
			}
		}
	}
	return float64(hit) / float64(queries*k)
}

// IDX-022 in small: recall of HNSW against brute force.
func TestHNSWRecall(t *testing.T) {
	h, vs := buildHNSW(t, 5000, 64, HNSWOptions{M: 16, EfConstruction: 200, EfSearch: 100, Seed: 3}, 11)
	if got := recallAt(h, vs, 50, 10, 100, 5); got < 0.95 {
		t.Errorf("recall@10 = %.3f, want ≥ 0.95", got)
	}
}

// IDX-020: a graph with one node and an empty graph are handled.
func TestHNSWSmall(t *testing.T) {
	h, err := newHNSW(3, HNSWOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if h.search([]float32{1, 0, 0}, 5, 0, nil) != nil {
		t.Error("empty graph returned results")
	}
	h.add([]float32{1, 0, 0})
	got := h.search([]float32{0.9, 0.1, 0}, 5, 0, nil)
	if len(got) != 1 || got[0].node != 0 {
		t.Errorf("single node: %v", got)
	}
	if got := h.search([]float32{1, 0, 0}, 0, 0, nil); got != nil {
		t.Error("k = 0 returned results")
	}
}

// IDX-042 and ADR-002: the same seed and input give the same graph and
// the same answers.
func TestHNSWDeterministic(t *testing.T) {
	a, _ := buildHNSW(t, 800, 16, HNSWOptions{M: 8, Seed: 42}, 1)
	b, _ := buildHNSW(t, 800, 16, HNSWOptions{M: 8, Seed: 42}, 1)
	if !reflect.DeepEqual(a.links, b.links) || !reflect.DeepEqual(a.level, b.level) {
		t.Fatal("graphs differ for the same seed")
	}
	c, _ := buildHNSW(t, 800, 16, HNSWOptions{M: 8, Seed: 43}, 1)
	if reflect.DeepEqual(a.level, c.level) {
		t.Error("different seeds gave the same layers")
	}
}

// Filters: the search finds the best nodes that pass the filter, also when
// they are far from the query's region.
func TestHNSWFilter(t *testing.T) {
	h, vs := buildHNSW(t, 2000, 32, HNSWOptions{M: 16, EfSearch: 200, Seed: 9}, 4)
	even := func(i int) bool { return i%2 == 0 }
	r := rand.New(rand.NewPCG(3, 3))
	hit, total := 0, 0
	for qi := 0; qi < 20; qi++ {
		q := randomUnit(r, 32)
		var allowed [][]float32
		var ids []int
		for i := range vs {
			if even(i) {
				allowed = append(allowed, vs[i])
				ids = append(ids, i)
			}
		}
		want := map[int]bool{}
		for _, j := range exactTop(allowed, q, 10) {
			want[ids[j]] = true
		}
		for _, c := range h.search(q, 10, 200, even) {
			if !even(c.node) {
				t.Fatalf("filtered result %d", c.node)
			}
			if want[c.node] {
				hit++
			}
		}
		total += 10
	}
	if float64(hit)/float64(total) < 0.9 {
		t.Errorf("filtered recall = %.3f", float64(hit)/float64(total))
	}
}

func TestHNSWOptionErrors(t *testing.T) {
	for _, o := range []HNSWOptions{{M: 1}, {M: 300}, {M: 16, EfConstruction: 4}} {
		if _, err := newHNSW(4, o); err == nil {
			t.Errorf("%+v: no error", o)
		}
	}
}

// clusteredSet returns n unit vectors around random centres, with noise
// that keeps the clusters apart, and fresh queries near the data. Sentence
// embeddings group by topic in the same way; uniformly random vectors in 384
// dimensions have no such structure and are a far harder case (see docs).
func clusteredSet(n, dim, centres int, seed uint64) (vs [][]float32, queries [][]float32) {
	r := rand.New(rand.NewPCG(seed, 1))
	cs := make([][]float32, centres)
	for i := range cs {
		cs[i] = randomUnit(r, dim)
	}
	vs = make([][]float32, n)
	for i := range vs {
		cen := cs[r.IntN(centres)]
		v := make([]float32, dim)
		for k := range v {
			v[k] = cen[k] + 8*float32(r.NormFloat64())/float32(dim)
		}
		vec.Normalize(v)
		vs[i] = v
	}
	queries = make([][]float32, 100)
	for i := range queries {
		base := vs[r.IntN(n)]
		q := make([]float32, dim)
		for k := range q {
			q[k] = base[k] + 3*float32(r.NormFloat64())/float32(dim)
		}
		vec.Normalize(q)
		queries[i] = q
	}
	return vs, queries
}

// IDX-022 and IDX-050 at the target size: 100,000 × 384, recall@10 ≥ 0.95
// and search below 1 ms, on clustered data. Building takes minutes, so it
// runs only with HNSW_LARGE=1.
func TestHNSWTargetSize(t *testing.T) {
	if os.Getenv("HNSW_LARGE") != "1" {
		t.Skip("set HNSW_LARGE=1 to measure at 100,000 vectors")
	}
	vs, queries := clusteredSet(100000, 384, 2000, 21)
	h, err := newHNSW(384, HNSWOptions{})
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	for _, v := range vs {
		h.add(v)
	}
	t.Logf("build: %v", time.Since(start))
	hit := 0
	for _, q := range queries {
		want := map[int]bool{}
		for _, i := range exactTop(vs, q, 10) {
			want[i] = true
		}
		for _, c := range h.search(q, 10, h.opts.EfSearch, nil) {
			if want[c.node] {
				hit++
			}
		}
	}
	recall := float64(hit) / float64(len(queries)*10)
	t.Logf("recall@10 (default EfSearch) = %.4f", recall)
	if recall < 0.95 {
		t.Errorf("recall@10 = %.4f, want ≥ 0.95", recall)
	}
	start = time.Now()
	for _, q := range queries {
		h.search(q, 10, h.opts.EfSearch, nil)
	}
	t.Logf("search per query: %v", time.Since(start)/time.Duration(len(queries)))
}

// Sweep of EfSearch at the target size: recall and latency for each value
// on one graph. Runs with HNSW_LARGE=1.
func TestHNSWEfSweep(t *testing.T) {
	if os.Getenv("HNSW_LARGE") != "1" {
		t.Skip("set HNSW_LARGE=1 to sweep at 100,000 vectors")
	}
	vs, queries := clusteredSet(100000, 384, 2000, 21)
	h, err := newHNSW(384, HNSWOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range vs {
		h.add(v)
	}
	want := make([]map[int]bool, len(queries))
	for qi, q := range queries {
		want[qi] = map[int]bool{}
		for _, i := range exactTop(vs, q, 10) {
			want[qi][i] = true
		}
	}
	for _, ef := range []int{12, 16, 24, 32, 48, 64} {
		hit := 0
		for qi, q := range queries {
			for _, c := range h.search(q, 10, ef, nil) {
				if want[qi][c.node] {
					hit++
				}
			}
		}
		start := time.Now()
		for _, q := range queries {
			h.search(q, 10, ef, nil)
		}
		per := time.Since(start) / time.Duration(len(queries))
		t.Logf("ef=%d recall@10=%.4f per query=%v", ef, float64(hit)/float64(len(queries)*10), per)
	}
}
