package index

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"sort"
	"strconv"
	"sync"
	"testing"
	"time"
)

const testModel = "test-model@1/float32"

func newIndex(t testing.TB, opts Options) *Index {
	t.Helper()
	if opts.ModelID == "" {
		opts.ModelID = testModel
	}
	if opts.Dim == 0 {
		opts.Dim = 16
	}
	ix, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	return ix
}

func randVec(r *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = r.Float32()*2 - 1
	}
	return v
}

func cosine(a, b []float32) float64 {
	var d, na, nb float64
	for i := range a {
		d += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return d / math.Sqrt(na*nb)
}

// fill adds n random entries with metadata to a namespace.
func fill(t testing.TB, ix *Index, r *rand.Rand, ns string, n int) map[string]Entry {
	t.Helper()
	out := map[string]Entry{}
	var es []Entry
	for i := range n {
		e := Entry{
			ID:     fmt.Sprintf("%s-%05d", ns, i),
			Vector: randVec(r, ix.Dim()),
			Meta: Metadata{
				"importance": Int(int64(i % 10)),
				"weight":     Float(float64(i) / 10),
				"when":       Time(time.Date(2026, 1, 1, 0, 0, i, 0, time.UTC)),
				"kind":       String([]string{"memory", "fact", "reflection"}[i%3]),
				"secret":     Bool(i%7 == 0),
				"topics":     Tags([]string{"kaffee", "arbeit", "familie"}[i%3], "alltag"),
			},
		}
		es = append(es, e)
		out[e.ID] = e
	}
	if err := ix.Upsert(ns, es...); err != nil {
		t.Fatal(err)
	}
	return out
}

// naive computes the expected hits by scoring everything.
func naive(entries map[string]Entry, ns string, q Query) []Hit {
	var hits []Hit
	for _, e := range entries {
		if q.Filter != nil && !q.Filter.match(e.Meta) {
			continue
		}
		s := float32(cosine(q.Vector, e.Vector))
		if q.UseMinScore && s < q.MinScore {
			continue
		}
		hits = append(hits, Hit{ID: e.ID, Namespace: ns, Score: s})
	}
	sort.Slice(hits, func(a, b int) bool {
		if hits[a].Score != hits[b].Score {
			return hits[a].Score > hits[b].Score
		}
		return hits[a].ID < hits[b].ID
	})
	return hits[:min(q.K, len(hits))]
}

func sameIDs(a, b []Hit) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].ID != b[i].ID || a[i].Namespace != b[i].Namespace {
			return false
		}
	}
	return true
}

// IDX-011, IDX-012, IDX-020: exact search equals the naive reference, with
// and without filters.
func TestSearchMatchesNaive(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	ix := newIndex(t, Options{})
	entries := fill(t, ix, r, "lea", 500)
	filters := []Filter{
		nil,
		Eq("kind", String("fact")),
		Ne("kind", String("fact")),
		Gt("importance", Int(6)),
		Le("weight", Float(10)),
		And(Ge("importance", Int(3)), Lt("importance", Float(5.5))),
		Or(Eq("secret", Bool(true)), HasTag("topics", "kaffee")),
		Not(HasTag("topics", "alltag")),
		In("kind", String("fact"), String("reflection")),
		Ge("when", Time(time.Date(2026, 1, 1, 0, 5, 0, 0, time.UTC))),
		Exists("importance"),
		Eq("missing", Int(1)),
		Lt("kind", Int(3)), // incomparable kinds never match
	}
	for fi, f := range filters {
		for range 5 {
			q := Query{Vector: randVec(r, 16), Namespaces: []string{"lea"}, K: 7, Filter: f}
			got, err := ix.Search(q)
			if err != nil {
				t.Fatal(err)
			}
			want := naive(entries, "lea", q)
			if !sameIDs(got, want) {
				t.Fatalf("filter %d (%v): got %v, want %v", fi, f, ids(got), ids(want))
			}
			for i := range got {
				if math.Abs(float64(got[i].Score-want[i].Score)) > 1e-5 {
					t.Errorf("score %v, want %v", got[i].Score, want[i].Score)
				}
				if f != nil && !f.match(got[i].Meta) {
					t.Errorf("hit %s does not match the filter", got[i].ID)
				}
			}
		}
	}
	// Filters are applied during the search: K hits even if most entries
	// are excluded.
	q := Query{Vector: randVec(r, 16), Namespaces: []string{"lea"}, K: 20, Filter: Eq("importance", Int(9))}
	if got, _ := ix.Search(q); len(got) != 20 {
		t.Errorf("%d hits with a selective filter, want 20", len(got))
	}
	// MinScore.
	q = Query{Vector: randVec(r, 16), Namespaces: []string{"lea"}, K: 500, MinScore: 0.5, UseMinScore: true}
	got, _ := ix.Search(q)
	if !sameIDs(got, naive(entries, "lea", q)) {
		t.Error("MinScore differs from naive")
	}
	for _, h := range got {
		if h.Score < 0.5 {
			t.Errorf("hit below MinScore: %v", h.Score)
		}
	}
}

func ids(hs []Hit) []string {
	out := make([]string, len(hs))
	for i, h := range hs {
		out[i] = h.Namespace + "/" + h.ID
	}
	return out
}

// IDX-003, IDX-004: namespaces are separate; a search over several reports
// the namespace of each hit.
func TestNamespaces(t *testing.T) {
	ix := newIndex(t, Options{Dim: 2})
	ix.Upsert("lea", Entry{ID: "a", Vector: []float32{1, 0}})
	ix.Upsert("jonas", Entry{ID: "a", Vector: []float32{0.9, 0.1}}, Entry{ID: "b", Vector: []float32{0, 1}})
	ix.Upsert("world", Entry{ID: "x", Vector: []float32{1, 0.05}})
	q := Query{Vector: []float32{1, 0}, Namespaces: []string{"lea"}, K: 10}
	got, _ := ix.Search(q)
	if len(got) != 1 || got[0].Namespace != "lea" {
		t.Errorf("lea only: %v", ids(got))
	}
	q.Namespaces = []string{"world", "lea", "lea", "nobody"}
	got, _ = ix.Search(q)
	if !sameIDs(got, []Hit{{ID: "a", Namespace: "lea"}, {ID: "x", Namespace: "world"}}) {
		t.Errorf("lea+world: %v", ids(got))
	}
	if ns := ix.Namespaces(); len(ns) != 3 || ns[0] != "jonas" {
		t.Errorf("Namespaces = %v", ns)
	}
}

// SEL-041 style: equal scores are ordered by namespace, then ID, whatever
// the insertion order or the parallel split.
func TestTiesDeterministic(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	v := randVec(r, 16)
	var es []Entry
	for i := range 20000 {
		es = append(es, Entry{ID: fmt.Sprintf("id-%05d", (i*7919)%20000), Vector: v})
	}
	// Exact search: ties are broken by ID. HNSW (above 5,000 entries) is
	// deterministic too, but does not promise this tie order.
	ix := newIndex(t, Options{ApproximateFrom: -1})
	if err := ix.Upsert("a", es[:10000]...); err != nil {
		t.Fatal(err)
	}
	ix.Upsert("b", es[10000:]...)
	q := Query{Vector: v, Namespaces: []string{"b", "a"}, K: 5}
	par, _ := ix.Search(q)
	ser, _ := ix.search(q, 1)
	if !sameIDs(par, ser) {
		t.Fatalf("parallel %v, serial %v", ids(par), ids(ser))
	}
	// All scores are equal: namespace "a" comes first, then the smallest IDs.
	var inA []string
	for _, e := range es[:10000] {
		inA = append(inA, "a/"+e.ID)
	}
	sort.Strings(inA)
	for i, id := range ids(par) {
		if id != inA[i] {
			t.Fatalf("ties: %v, want %v", ids(par), inA[:5])
		}
	}
}

// IDX-010
func TestCRUD(t *testing.T) {
	ix := newIndex(t, Options{Dim: 2})
	meta := Metadata{"tags": Tags("b", "a", "a")}
	v := []float32{1, 2}
	if err := ix.Upsert("n", Entry{ID: "x", Vector: v, Meta: meta}); err != nil {
		t.Fatal(err)
	}
	v[0] = 99 // the index keeps a copy
	meta["tags"] = Int(1)
	e, ok := ix.Get("n", "x")
	if !ok || e.Vector[0] != 1 || !e.Meta["tags"].HasTag("a") || len(e.Meta["tags"].TagsValue()) != 2 {
		t.Fatalf("Get = %+v", e)
	}
	ix.Upsert("n", Entry{ID: "x", Vector: []float32{3, 4}})
	if e, _ := ix.Get("n", "x"); e.Vector[0] != 3 || ix.Len("n") != 1 {
		t.Errorf("replace: %+v, len %d", e, ix.Len("n"))
	}
	if ix.Delete("n", "x", "nope") != 1 || ix.Len("n") != 0 {
		t.Error("delete")
	}
	if _, ok := ix.Get("n", "x"); ok {
		t.Error("deleted entry found")
	}
	if ix.Delete("missing", "x") != 0 {
		t.Error("delete in missing namespace")
	}
	if _, ok := ix.Get("missing", "x"); ok || ix.Len("missing") != 0 {
		t.Error("missing namespace")
	}
	for i := range 5 {
		ix.Upsert("n", Entry{ID: fmt.Sprint(4 - i), Vector: []float32{1, float32(i)}})
	}
	var order []string
	ix.Range("n", func(e Entry) bool { order = append(order, e.ID); return len(order) < 4 })
	if fmt.Sprint(order) != "[0 1 2 3]" {
		t.Errorf("Range order %v", order)
	}
	ix.Range("missing", func(Entry) bool { t.Error("called"); return true })
}

// IDX-014
func TestNamespaceOperations(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for _, opts := range []Options{{}, {Storage: Int8}, {Storage: Int8, KeepFloat: true}} {
		ix := newIndex(t, opts)
		fill(t, ix, r, "lea", 50)
		if err := ix.CopyNamespace("lea", "lea-kopie"); err != nil {
			t.Fatal(err)
		}
		q := Query{Vector: randVec(r, 16), K: 5}
		q.Namespaces = []string{"lea"}
		a, _ := ix.Search(q)
		q.Namespaces = []string{"lea-kopie"}
		b, _ := ix.Search(q)
		for i := range a {
			if a[i].ID != b[i].ID || a[i].Score != b[i].Score {
				t.Fatalf("%v: copy differs", opts.Storage)
			}
		}
		if err := ix.RenameNamespace("lea-kopie", "lea-alt"); err != nil {
			t.Fatal(err)
		}
		if ix.Len("lea-kopie") != 0 || ix.Len("lea-alt") != 50 {
			t.Error("rename")
		}
		if !ix.DeleteNamespace("lea-alt") || ix.DeleteNamespace("lea-alt") {
			t.Error("delete namespace")
		}
		for _, err := range []error{
			ix.CopyNamespace("nope", "x"),
			ix.CopyNamespace("lea", ""),
			ix.RenameNamespace("nope", "x"),
			ix.RenameNamespace("lea", ""),
		} {
			if !errors.Is(err, ErrInvalid) {
				t.Errorf("err = %v", err)
			}
		}
		fill(t, ix, r, "jonas", 3)
		if err := ix.RenameNamespace("lea", "jonas"); !errors.Is(err, ErrInvalid) {
			t.Errorf("rename onto existing: %v", err)
		}
		if ix.CopyNamespace("lea", "lea") != nil || ix.RenameNamespace("lea", "lea") != nil {
			t.Error("self copy/rename")
		}
	}
}

// IDX-030: int8 storage finds nearly the same neighbours; with KeepFloat the
// scores are exact.
func TestInt8Storage(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	dim := 64
	f := newIndex(t, Options{Dim: dim})
	q8 := newIndex(t, Options{Dim: dim, Storage: Int8})
	qk := newIndex(t, Options{Dim: dim, Storage: Int8, KeepFloat: true})
	var es []Entry
	for i := range 2000 {
		es = append(es, Entry{ID: fmt.Sprintf("%04d", i), Vector: randVec(r, dim)})
	}
	for _, ix := range []*Index{f, q8, qk} {
		if err := ix.Upsert("n", es...); err != nil {
			t.Fatal(err)
		}
	}
	var recall8, recallK float64
	const queries = 50
	for range queries {
		q := Query{Vector: randVec(r, dim), Namespaces: []string{"n"}, K: 10}
		want, _ := f.Search(q)
		a, _ := q8.Search(q)
		b, _ := qk.Search(q)
		recall8 += overlap(want, a)
		recallK += overlap(want, b)
		for i := range b {
			if math.Abs(float64(b[i].Score-float32(cosine(q.Vector, es[mustAtoi(b[i].ID)].Vector)))) > 1e-5 {
				t.Fatalf("rescored score %v not exact", b[i].Score)
			}
		}
	}
	recall8 /= queries
	recallK /= queries
	t.Logf("recall@10 int8 %.3f, int8+rescoring %.3f", recall8, recallK)
	if recall8 < 0.9 || recallK < 0.99 {
		t.Errorf("recall int8 %.3f, rescored %.3f", recall8, recallK)
	}
	e, _ := q8.Get("n", "0001")
	if c := cosine(e.Vector, es[1].Vector); c < 0.999 {
		t.Errorf("dequantized vector cosine %v", c)
	}
}

func mustAtoi(s string) int {
	i, err := strconv.Atoi(s)
	if err != nil {
		panic(err)
	}
	return i
}

func overlap(a, b []Hit) float64 {
	set := map[string]bool{}
	for _, h := range a {
		set[h.ID] = true
	}
	n := 0
	for _, h := range b {
		if set[h.ID] {
			n++
		}
	}
	return float64(n) / float64(len(a))
}

// IDX-031: deleted entries are removed by compaction, manual or automatic.
func TestCompaction(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	ix := newIndex(t, Options{CompactRatio: 0.5})
	entries := fill(t, ix, r, "n", 200)
	for i := 0; i < 100; i++ {
		id := fmt.Sprintf("n-%05d", i)
		ix.Delete("n", id)
		delete(entries, id)
	}
	// 100 of 200 deleted is not above the ratio of 0.5 yet.
	if s := ix.Stats("n"); s.Deleted != 100 || s.Live != 100 || s.Bytes == 0 {
		t.Errorf("before compaction: %+v", s)
	}
	ix.Delete("n", "n-00150")
	delete(entries, "n-00150")
	if s := ix.Stats("n"); s.Deleted != 0 || s.Live != 99 {
		t.Errorf("automatic compaction: %+v", s)
	}
	ix.Delete("n", "n-00100")
	delete(entries, "n-00100")
	ix.Compact("n", "missing")
	ix.Compact()
	if s := ix.Stats("n"); s.Deleted != 0 {
		t.Errorf("manual compaction: %+v", s)
	}
	q := Query{Vector: randVec(r, 16), Namespaces: []string{"n"}, K: 10}
	got, _ := ix.Search(q)
	if !sameIDs(got, naive(entries, "n", q)) {
		t.Error("search after compaction differs")
	}
	if ix.Stats("missing") != (Stats{}) {
		t.Error("stats of missing namespace")
	}
}

// IDX-005 and argument checks.
func TestErrors(t *testing.T) {
	for _, o := range []Options{{Dim: 4}, {ModelID: "m"}, {ModelID: "m", Dim: -1}, {ModelID: "m", Dim: 4, Storage: 9}} {
		if _, err := New(o); !errors.Is(err, ErrInvalid) {
			t.Errorf("New(%+v): %v", o, err)
		}
	}
	ix := newIndex(t, Options{Dim: 2})
	cases := map[string]error{
		"dimension": ix.Upsert("n", Entry{ID: "a", Vector: []float32{1}}),
		"nan":       ix.Upsert("n", Entry{ID: "a", Vector: []float32{float32(math.NaN()), 1}}),
		"empty id":  ix.Upsert("n", Entry{Vector: []float32{1, 1}}),
		"empty ns":  ix.Upsert("", Entry{ID: "a", Vector: []float32{1, 1}}),
		"untyped":   ix.Upsert("n", Entry{ID: "a", Vector: []float32{1, 1}, Meta: Metadata{"x": {}}}),
		"no name":   ix.Upsert("n", Entry{ID: "a", Vector: []float32{1, 1}, Meta: Metadata{"": Int(1)}}),
	}
	for name, err := range cases {
		if err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if !errors.Is(cases["dimension"], ErrDimensionMismatch) {
		t.Errorf("dimension: %v", cases["dimension"])
	}
	if ix.Len("n") != 0 {
		t.Error("failed upsert stored entries")
	}
	q := Query{Vector: []float32{1, 0}, Namespaces: []string{"n"}, K: 1}
	for name, mod := range map[string]func(*Query){
		"k":         func(q *Query) { q.K = 0 },
		"ns":        func(q *Query) { q.Namespaces = nil },
		"dimension": func(q *Query) { q.Vector = []float32{1} },
		"model":     func(q *Query) { q.ModelID = "other" },
	} {
		qq := q
		mod(&qq)
		if _, err := ix.Search(qq); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	q.ModelID = testModel
	if _, err := ix.Search(q); err != nil {
		t.Error(err)
	}
	if err := ix.CheckModel("other"); !errors.Is(err, ErrModelMismatch) {
		t.Errorf("CheckModel: %v", err)
	}
	if _, err := ix.SearchBatch([]Query{q, {}}); err == nil {
		t.Error("batch with invalid query")
	}
}

// IDX-013: batch search equals single searches.
func TestSearchBatch(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 12))
	ix := newIndex(t, Options{})
	fill(t, ix, r, "n", 300)
	var qs []Query
	for range 40 {
		qs = append(qs, Query{Vector: randVec(r, 16), Namespaces: []string{"n"}, K: 5})
	}
	batch, err := ix.SearchBatch(qs)
	if err != nil {
		t.Fatal(err)
	}
	for i, q := range qs {
		single, _ := ix.Search(q)
		if !sameIDs(single, batch[i]) {
			t.Errorf("query %d differs", i)
		}
	}
}

// IDX-015: concurrent readers and writers (run with -race).
func TestConcurrency(t *testing.T) {
	r := rand.New(rand.NewPCG(13, 14))
	ix := newIndex(t, Options{})
	fill(t, ix, r, "n", 200)
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rr := rand.New(rand.NewPCG(uint64(g), 1))
			for i := range 100 {
				switch i % 4 {
				case 0:
					ix.Upsert("n", Entry{ID: fmt.Sprintf("g%d-%d", g, i), Vector: randVec(rr, 16)})
				case 1:
					ix.Delete("n", fmt.Sprintf("n-%05d", rr.IntN(200)))
				default:
					if _, err := ix.Search(Query{Vector: randVec(rr, 16), Namespaces: []string{"n"}, K: 3}); err != nil {
						t.Error(err)
					}
				}
			}
		}()
	}
	wg.Wait()
}

func TestValues(t *testing.T) {
	now := time.Date(2026, 11, 27, 8, 30, 0, 0, time.UTC)
	cases := []struct {
		v    Value
		kind Kind
		str  string
	}{
		{String("Lea"), KindString, `"Lea"`},
		{Int(7), KindInt, "7"},
		{Float(2.5), KindFloat, "2.5"},
		{Time(now), KindTime, "2026-11-27T08:30:00Z"},
		{Bool(true), KindBool, "true"},
		{Tags("b", "a"), KindTags, "[a b]"},
	}
	for _, c := range cases {
		if c.v.Kind() != c.kind || c.v.String() != c.str || c.kind.String() == "" {
			t.Errorf("%v: kind %v, string %q", c.v, c.v.Kind(), c.v.String())
		}
		if !c.v.Equal(c.v) {
			t.Errorf("%v not equal to itself", c.v)
		}
	}
	if !Int(2).Equal(Float(2)) || Int(2).Equal(String("2")) || Bool(true).Equal(Bool(false)) {
		t.Error("Equal")
	}
	if !Time(now).TimeValue().Equal(now) || String("x").Str() != "x" || Int(3).IntValue() != 3 ||
		Float(1.5).FloatValue() != 1.5 || !Bool(true).BoolValue() || Int(4).FloatValue() != 4 {
		t.Error("accessors")
	}
	if (Value{}).String() != "<invalid>" || Kind(99).String() == "" {
		t.Error("invalid value")
	}
	if Tags("a").HasTag("b") || String("a").HasTag("a") {
		t.Error("HasTag")
	}
	if Metadata(nil).Clone() != nil {
		t.Error("nil clone")
	}
	f := And(Eq("a", Int(1)), Or(Lt("b", Int(2)), Not(HasTag("c", "x"))), Exists("d"))
	if f.String() == "" || Ge("a", Int(1)).String() == "" || Le("a", Int(1)).String() == "" || Gt("a", Int(1)).String() == "" {
		t.Error("filter strings")
	}
	if Or().match(Metadata{}) || !And().match(Metadata{}) {
		t.Error("empty and/or")
	}
	if Storage(9).String() != "float32" || Int8.String() != "int8" {
		t.Error("storage names")
	}
}

// IDX-050: exact search in 10,000 × 384 vectors.
func BenchmarkSearch(b *testing.B) {
	r := rand.New(rand.NewPCG(15, 16))
	for _, st := range []Storage{Float32, Int8} {
		ix := newIndex(b, Options{Dim: 384, Storage: st})
		es := make([]Entry, 10000)
		for i := range es {
			es[i] = Entry{ID: fmt.Sprint(i), Vector: randVec(r, 384), Meta: Metadata{"i": Int(int64(i))}}
		}
		ix.Upsert("n", es...)
		q := Query{Vector: randVec(r, 384), Namespaces: []string{"n"}, K: 10}
		b.Run("10k-384/"+st.String(), func(b *testing.B) {
			for b.Loop() {
				if _, err := ix.Search(q); err != nil {
					b.Fatal(err)
				}
			}
		})
		fq := q
		fq.Filter = Lt("i", Int(5000))
		b.Run("10k-384-filter/"+st.String(), func(b *testing.B) {
			for b.Loop() {
				ix.Search(fq)
			}
		})
	}
}

// NFA-013: a search allocates its result and a constant amount that
// depends on K and the number of workers, not on the size of the index.
func TestSearchAllocationsIndependentOfSize(t *testing.T) {
	r := rand.New(rand.NewPCG(21, 22))
	perCall := func(size int) float64 {
		// The exact path is measured; HNSW has its own allocation behaviour.
		ix := newIndex(t, Options{Dim: 64, ApproximateFrom: -1})
		es := make([]Entry, size)
		for i := range es {
			es[i] = Entry{ID: strconv.Itoa(i), Vector: randVec(r, 64)}
		}
		if err := ix.Upsert("n", es...); err != nil {
			t.Fatal(err)
		}
		q := Query{Vector: randVec(r, 64), Namespaces: []string{"n"}, K: 10}
		ix.Search(q)
		var a, b runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&a)
		const n = 20
		for range n {
			if _, err := ix.Search(q); err != nil {
				t.Fatal(err)
			}
		}
		runtime.ReadMemStats(&b)
		return float64(b.TotalAlloc-a.TotalAlloc) / n
	}
	small, large := perCall(parallelMin), perCall(20*parallelMin)
	t.Logf("bytes per search: %d entries %.0f, %d entries %.0f", parallelMin, small, 20*parallelMin, large)
	// Both sizes are searched in parallel chunks; the larger index must not
	// allocate more.
	if large > small+2048 {
		t.Errorf("search allocates %.0f bytes for the 20× larger index, %.0f for the small one", large, small)
	}
}
