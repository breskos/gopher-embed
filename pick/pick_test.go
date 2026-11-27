package pick

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"sync"
	"testing"
	"time"
)

var now = time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC)

func near(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func mem(id string, sim float64, ago time.Duration, imp any) Candidate {
	return Candidate{ID: id, Text: id, Similarity: sim, Meta: map[string]any{"wann": now.Add(-ago), "wichtig": imp}}
}

// SEL-001 – SEL-005
func TestScore(t *testing.T) {
	s := Scorer{
		Weights:         Weights{Relevance: 1, Recency: 1, Importance: 1},
		TimeField:       "wann",
		ImportanceField: "wichtig",
		HalfLife:        24 * time.Hour,
		Now:             now,
		Normalization:   Fixed,
		ImportanceRange: [2]float64{0, 10},
	}
	cands := []Candidate{
		mem("alt-wichtig", 0.5, 48*time.Hour, 10),
		mem("neu", 0.5, 0, 0),
		mem("relevant", 0.9, 24*time.Hour, int64(5)),
		{ID: "ohne-meta", Similarity: 2},
	}
	got, err := s.Score(cands)
	if err != nil {
		t.Fatal(err)
	}
	byID := map[string]Scored{}
	for _, g := range got {
		byID[g.ID] = g
	}
	// Explanation parts (SEL-005).
	a := byID["alt-wichtig"]
	if !near(a.Recency, 0.25) || !near(a.Importance, 1) || !near(a.Relevance, 0.5) || !near(a.Score, 1.75) {
		t.Errorf("alt-wichtig: %+v", a)
	}
	r := byID["relevant"]
	if !near(r.Recency, 0.5) || !near(r.Importance, 0.5) || !near(r.Score, 1.9) {
		t.Errorf("relevant: %+v", r)
	}
	o := byID["ohne-meta"]
	if o.Recency != 0 || o.Importance != 0 || o.Relevance != 1 {
		t.Errorf("ohne-meta: %+v (fixed scale clamps relevance)", o)
	}
	if got[0].ID != "relevant" {
		t.Errorf("order %v", order(got))
	}
	// Weights change the order (SEL-001).
	s.Weights = Weights{Importance: 1}
	got, _ = s.Score(cands)
	if got[0].ID != "alt-wichtig" {
		t.Errorf("importance only: %v", order(got))
	}
}

func order(xs []Scored) string {
	ids := make([]string, len(xs))
	for i, x := range xs {
		ids[i] = x.ID
	}
	return strings.Join(ids, ",")
}

// SEL-003: min-max scaling over the candidates.
func TestMinMax(t *testing.T) {
	s := Scorer{Weights: Weights{Relevance: 1, Importance: 1}, ImportanceField: "wichtig"}
	got, err := s.Score([]Candidate{mem("a", 0.2, 0, 4), mem("b", 0.6, 0, 8), mem("c", 0.4, 0, 6)})
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range got {
		want := map[string]float64{"a": 0, "b": 1, "c": 0.5}[g.ID]
		if !near(g.Relevance, want) || !near(g.Importance, want) {
			t.Errorf("%s: %+v", g.ID, g)
		}
	}
	// Equal values: component 1 for all.
	got, _ = s.Score([]Candidate{mem("a", 0.3, 0, 1), mem("b", 0.3, 0, 1)})
	if got[0].Relevance != 1 || got[1].Importance != 1 {
		t.Errorf("equal values: %+v", got)
	}
	if got, _ := s.Score(nil); len(got) != 0 {
		t.Error("empty input")
	}
}

// SEL-041: ties are ordered by ID, whatever the input order.
func TestDeterministicTies(t *testing.T) {
	s := Scorer{Weights: Weights{Relevance: 1}, Normalization: Fixed}
	var cands []Candidate
	for _, id := range []string{"d", "b", "a", "c"} {
		cands = append(cands, Candidate{ID: id, Similarity: 0.5})
	}
	got, _ := s.Score(cands)
	if order(got) != "a,b,c,d" {
		t.Errorf("ties: %s", order(got))
	}
}

func TestScorerErrors(t *testing.T) {
	bad := []Scorer{
		{Weights: Weights{Relevance: -1}},
		{Weights: Weights{Recency: 1}},
		{Weights: Weights{Importance: 1}},
		{Weights: Weights{Relevance: 1}, Normalization: Fixed, RelevanceRange: [2]float64{1, 1}},
		{Weights: Weights{Relevance: 1}, Normalization: 9},
		{Weights: Weights{Relevance: math.NaN()}},
	}
	for i, s := range bad {
		if _, err := s.Score([]Candidate{{ID: "x"}}); !errors.Is(err, ErrInvalid) {
			t.Errorf("case %d: %v", i, err)
		}
	}
	c := Candidate{Meta: map[string]any{"f32": float32(1.5), "i": 2, "i32": int32(3), "u8": uint8(4), "u": uint(5), "s": "x"}}
	for k, want := range map[string]float64{"f32": 1.5, "i": 2, "i32": 3, "u8": 4, "u": 5} {
		if v, ok := c.Number(k); !ok || v != want {
			t.Errorf("Number(%s) = %v, %v", k, v, ok)
		}
	}
	if _, ok := c.Number("s"); ok {
		t.Error("string as number")
	}
	if _, ok := c.Time("s"); ok {
		t.Error("string as time")
	}
}

func scored(id string, score float64, v ...float32) Scored {
	return Scored{Candidate: Candidate{ID: id, Text: id, Vector: v}, Score: score}
}

// SEL-010
func TestMMR(t *testing.T) {
	cands := []Scored{
		scored("kaffee1", 0.9, 1, 0, 0),
		scored("kaffee2", 0.89, 0.99, 0.1, 0),
		scored("kaffee3", 0.88, 0.98, 0.15, 0),
		scored("regen", 0.6, 0, 1, 0),
		scored("jonas", 0.5, 0, 0, 1),
	}
	got, err := MMR(cands, 3, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// After kaffee1 the other coffee entries are penalized; regen (0.6) and
	// jonas (0.5) are unrelated to kaffee1, so regen comes first.
	if order(got) != "kaffee1,regen,jonas" {
		t.Errorf("λ=0.5: %s", order(got))
	}
	got, _ = MMR(cands, 3, 1)
	if order(got) != "kaffee1,kaffee2,kaffee3" {
		t.Errorf("λ=1 must follow the score: %s", order(got))
	}
	got, _ = MMR(cands, 10, 0.7)
	if len(got) != 5 {
		t.Errorf("k larger than input: %d", len(got))
	}
	if _, err := MMR(cands, 2, 1.5); !errors.Is(err, ErrInvalid) {
		t.Error("λ out of range")
	}
	if _, err := MMR([]Scored{scored("a", 1, 1), scored("b", 1)}, 2, 0.5); !errors.Is(err, ErrInvalid) {
		t.Error("missing vector")
	}
	if got, _ := MMR(nil, 3, 0.5); len(got) != 0 {
		t.Error("empty input")
	}
}

// SEL-011
func TestRemoveDuplicates(t *testing.T) {
	a := scored("a", 0.9, 1, 0)
	a.Importance, a.Recency = 0.2, 0.1
	b := scored("b", 0.5, 1, 0.01) // near-duplicate of a
	b.Importance, b.Recency = 0.9, 0.9
	c := scored("c", 0.7, 0, 1)
	cands := []Scored{a, b, c}
	for keep, want := range map[Keep]string{KeepHigherScore: "a,c", KeepMoreImportant: "c,b", KeepNewer: "c,b"} {
		got, err := RemoveDuplicates(cands, 0.99, keep)
		if err != nil {
			t.Fatal(err)
		}
		if order(got) != want {
			t.Errorf("keep %d: %s, want %s", keep, order(got), want)
		}
	}
	got, _ := RemoveDuplicates(cands, 1.01, KeepHigherScore)
	if len(got) != 3 {
		t.Error("threshold above 1 must keep all")
	}
	if _, err := RemoveDuplicates(cands, 0.9, 9); !errors.Is(err, ErrInvalid) {
		t.Error("unknown keep rule")
	}
	if _, err := RemoveDuplicates([]Scored{scored("x", 1)}, 0.9, KeepNewer); !errors.Is(err, ErrInvalid) {
		t.Error("missing vector")
	}
}

func words(s string) int { return len(strings.Fields(s)) }

func textScored(id, text string, score float64) Scored {
	return Scored{Candidate: Candidate{ID: id, Text: text, Meta: map[string]any{"wann": now.Add(-time.Duration(score * float64(time.Hour)))}}, Score: score}
}

// SEL-020 – SEL-022
func TestFill(t *testing.T) {
	memories := []Scored{
		textScored("m1", "eins zwei drei", 0.9),
		textScored("m2", "eins zwei drei vier fünf", 0.8),
		textScored("m3", "eins", 0.7),
		textScored("m4", "eins zwei", 0.6),
	}
	facts := []Scored{
		textScored("f1", "eins zwei", 0.9),
		textScored("f2", "eins zwei drei", 0.5),
	}
	opts := BudgetOptions{Count: words}
	res, err := Fill([]Pot{{Name: "erinnerungen", Budget: 6, Candidates: memories}, {Name: "fakten", Budget: 2, Candidates: facts}}, opts)
	if err != nil {
		t.Fatal(err)
	}
	// m2 does not fit after m1; m3 and m4 still do.
	if order(res[0].Selected) != "m1,m3,m4" || res[0].Used != 6 {
		t.Errorf("memories: %s used %d", order(res[0].Selected), res[0].Used)
	}
	if order(res[1].Selected) != "f1" || res[1].Used != 2 || res[1].Name != "fakten" {
		t.Errorf("facts: %+v", res[1])
	}
	// With carry-over the unused budget moves to other pots.
	res, _ = Fill([]Pot{{Name: "fakten", Budget: 5, Candidates: facts[:1]}, {Name: "erinnerungen", Budget: 4, Candidates: memories}}, BudgetOptions{Count: words, CarryOver: true})
	// Facts leave 3 tokens; memories first take m1 and m3 (4 tokens), then
	// m4 (2 tokens) from the carried-over budget; m2 (5) never fits.
	if res[0].Used != 2 || order(res[1].Selected) != "m1,m3,m4" || res[1].Used != 6 || res[1].Budget != 6 {
		t.Errorf("carry-over: %+v / %+v", res[0], res[1])
	}
	// Chronological output.
	sel, err := FillOne(memories, 100, BudgetOptions{Count: words, Order: Chronological, OrderTimeField: "wann"})
	if err != nil {
		t.Fatal(err)
	}
	if order(sel) != "m1,m2,m3,m4" {
		t.Errorf("chronological: %s", order(sel))
	}
	// Duplicated IDs are taken once.
	sel, _ = FillOne(append(memories[:1:1], memories[0]), 100, opts)
	if len(sel) != 1 {
		t.Errorf("duplicate ID selected twice")
	}
	if _, err := Fill(nil, BudgetOptions{}); !errors.Is(err, ErrInvalid) {
		t.Error("missing counter")
	}
	if _, err := Fill([]Pot{{Budget: -1}}, opts); !errors.Is(err, ErrInvalid) {
		t.Error("negative budget")
	}
	if _, err := FillOne(nil, 1, BudgetOptions{Count: words, Order: Chronological}); !errors.Is(err, ErrInvalid) {
		t.Error("chronological without field")
	}
	noTime := []Scored{{Candidate: Candidate{ID: "x", Text: "a"}}, textScored("y", "b", 1)}
	sel, _ = FillOne(noTime, 10, BudgetOptions{Count: words, Order: Chronological, OrderTimeField: "wann"})
	if order(sel) != "x,y" {
		t.Errorf("missing time first: %s", order(sel))
	}
}

// SEL-030 – SEL-033
func TestCache(t *testing.T) {
	c, err := NewCache[string](CacheOptions{Threshold: 0.95, MaxEntries: 2, MaxAge: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	lea := Scope(map[string]string{"figure": "lea", "task": "dialog"})
	if lea != Scope(map[string]string{"task": "dialog", "figure": "lea"}) {
		t.Fatal("scope depends on map order")
	}
	jonas := Scope(map[string]string{"figure": "jonas", "task": "dialog"})
	c.Put(lea, []float32{1, 0}, "Antwort A", now, 120)
	if h, ok := c.Get(lea, []float32{0.99, 0.05}, now.Add(time.Minute)); !ok || h.Value != "Antwort A" || h.Similarity < 0.95 || h.Age != time.Minute {
		t.Errorf("hit: %+v %v", h, ok)
	}
	if _, ok := c.Get(jonas, []float32{1, 0}, now); ok {
		t.Error("hit across scopes")
	}
	if _, ok := c.Get(lea, []float32{0, 1}, now); ok {
		t.Error("hit below threshold")
	}
	if _, ok := c.Get(lea, []float32{1, 0, 0}, now); ok {
		t.Error("hit with other dimension")
	}
	// Expiry in simulation time.
	if _, ok := c.Get(lea, []float32{1, 0}, now.Add(2*time.Hour)); ok {
		t.Error("expired entry hit")
	}
	// LRU eviction.
	c.Put(lea, []float32{1, 0}, "A", now, 1)
	c.Put(lea, []float32{0, 1}, "B", now, 1)
	c.Get(lea, []float32{1, 0}, now) // A is now most recently used
	c.Put(lea, []float32{-1, 0}, "C", now, 1)
	if _, ok := c.Get(lea, []float32{0, 1}, now); ok {
		t.Error("least recently used entry not evicted")
	}
	if h, ok := c.Get(lea, []float32{1, 0}, now); !ok || h.Value != "A" {
		t.Error("recently used entry evicted")
	}
	s := c.Stats()
	if s.Hits != 3 || s.Misses != 5 || s.Evictions != 1 || s.Expired != 1 || s.Entries != 2 || s.Saved != 122 || !near(s.HitRate(), 3.0/8) {
		t.Errorf("stats %+v", s)
	}
	c.Clear()
	if c.Stats().Entries != 0 || (CacheStats{}).HitRate() != 0 {
		t.Error("clear")
	}
	for _, o := range []CacheOptions{{Threshold: 2}, {MaxEntries: -1}, {MaxAge: -1}} {
		if _, err := NewCache[int](o); !errors.Is(err, ErrInvalid) {
			t.Errorf("%+v accepted", o)
		}
	}
	d, _ := NewCache[int](CacheOptions{})
	if d.opts.MaxEntries != 1000 {
		t.Error("default size")
	}
}

func TestCacheConcurrent(t *testing.T) {
	c, _ := NewCache[int](CacheOptions{Threshold: 0.99, MaxEntries: 50})
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r := rand.New(rand.NewPCG(uint64(g), 2))
			for i := range 200 {
				v := []float32{r.Float32(), r.Float32(), r.Float32()}
				if i%2 == 0 {
					c.Put(fmt.Sprint(g%2), v, i, now, 1)
				} else {
					c.Get(fmt.Sprint(g%2), v, now)
				}
			}
		}()
	}
	wg.Wait()
	if c.Stats().Entries > 50 {
		t.Error("size limit exceeded")
	}
}

func BenchmarkPipeline(b *testing.B) {
	r := rand.New(rand.NewPCG(1, 1))
	cands := make([]Candidate, 200)
	for i := range cands {
		v := make([]float32, 384)
		for k := range v {
			v[k] = r.Float32()
		}
		cands[i] = Candidate{ID: fmt.Sprint(i), Text: "Lea trinkt Kaffee im Café Krone.", Vector: v, Similarity: r.Float64(),
			Meta: map[string]any{"wann": now.Add(-time.Duration(i) * time.Hour), "wichtig": i % 10}}
	}
	s := Scorer{Weights: Weights{1, 1, 1}, TimeField: "wann", ImportanceField: "wichtig", HalfLife: 24 * time.Hour, Now: now}
	for b.Loop() {
		sc, _ := s.Score(cands)
		sc, _ = RemoveDuplicates(sc, 0.98, KeepMoreImportant)
		sc, _ = MMR(sc, 20, 0.7)
		FillOne(sc, 300, BudgetOptions{Count: words})
	}
}
