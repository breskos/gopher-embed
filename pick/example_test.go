package pick_test

import (
	"fmt"
	"strings"
	"time"

	"github.com/breskos/gopher-embed/pick"
)

func Example() {
	now := time.Date(2026, 11, 27, 18, 0, 0, 0, time.UTC) // simulation time
	memories := []pick.Candidate{
		{ID: "m1", Text: "Lea hat im Café Krone Kaffee getrunken.", Similarity: 0.86, Vector: []float32{1, 0.1, 0},
			Meta: map[string]any{"wann": now.Add(-2 * time.Hour), "wichtig": 2}},
		{ID: "m2", Text: "Lea war heute im Café Krone.", Similarity: 0.85, Vector: []float32{1, 0.12, 0},
			Meta: map[string]any{"wann": now.Add(-3 * time.Hour), "wichtig": 1}},
		{ID: "m3", Text: "Jonas hat seinen Job in der Bäckerei verloren.", Similarity: 0.78, Vector: []float32{0, 1, 0.2},
			Meta: map[string]any{"wann": now.Add(-48 * time.Hour), "wichtig": 9}},
		{ID: "m4", Text: "Es hat geregnet.", Similarity: 0.72, Vector: []float32{0, 0, 1},
			Meta: map[string]any{"wann": now.Add(-1 * time.Hour), "wichtig": 1}},
	}

	scored, err := pick.Scorer{
		Weights:         pick.Weights{Relevance: 1, Recency: 0.5, Importance: 1},
		TimeField:       "wann",
		ImportanceField: "wichtig",
		HalfLife:        24 * time.Hour,
		Now:             now,
		Normalization:   pick.Fixed,
		RelevanceRange:  [2]float64{0.7, 0.9}, // e5 similarities lie in a narrow band
		ImportanceRange: [2]float64{0, 10},
	}.Score(memories)
	if err != nil {
		panic(err)
	}
	unique, _ := pick.RemoveDuplicates(scored, 0.99, pick.KeepMoreImportant)
	words := func(s string) int { return len(strings.Fields(s)) }
	chosen, _ := pick.FillOne(unique, 15, pick.BudgetOptions{Count: words, Order: pick.Chronological, OrderTimeField: "wann"})
	for _, c := range chosen {
		fmt.Printf("%s %.2f (rel %.2f, rec %.2f, imp %.2f)\n", c.ID, c.Score, c.Relevance, c.Recency, c.Importance)
	}
	// m2 is a near-duplicate of m1 and less important; m4 does not fit into
	// the 15 words after m1 and m3. The output is chronological.
	// Output:
	// m3 1.43 (rel 0.40, rec 0.25, imp 0.90)
	// m1 1.47 (rel 0.80, rec 0.94, imp 0.20)
}
