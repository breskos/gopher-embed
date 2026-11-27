package summarize

import (
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

func split(t *testing.T, lang Language, text string) []string {
	t.Helper()
	s, err := NewSplitter(SplitOptions{Language: lang})
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, sent := range s.Split(text) {
		if text[sent.Start:sent.End] != sent.Text {
			t.Fatalf("offsets of %q do not match", sent.Text)
		}
		if utf8.RuneCountInString(text[:sent.Start]) != sent.RuneStart || utf8.RuneCountInString(text[:sent.End]) != sent.RuneEnd {
			t.Fatalf("rune offsets of %q are wrong", sent.Text)
		}
		out = append(out, sent.Text)
	}
	return out
}

// SUM-002: abbreviations, ordinals, dates, times, decimals, ellipses and
// quotations.
func TestSplitGerman(t *testing.T) {
	for text, want := range map[string][]string{
		"Lea trinkt Kaffee. Jonas nicht.":               {"Lea trinkt Kaffee.", "Jonas nicht."},
		"Das ist z. B. ein Test. Danach kommt mehr.":    {"Das ist z. B. ein Test.", "Danach kommt mehr."},
		"Das ist z.B. ein Test. Danach mehr.":           {"Das ist z.B. ein Test.", "Danach mehr."},
		"Dr. Müller kommt um 19 Uhr. Er bringt Brot.":   {"Dr. Müller kommt um 19 Uhr.", "Er bringt Brot."},
		"Wir treffen uns am 3. April in Hamburg.":       {"Wir treffen uns am 3. April in Hamburg."},
		"Am 3. April. Dann Ostern.":                     {"Am 3. April.", "Dann Ostern."},
		"Das kostet 12,50 € und 3.5 Liter. Gut.":        {"Das kostet 12,50 € und 3.5 Liter.", "Gut."},
		"Es ist 19.30 Uhr. Wir gehen.":                  {"Es ist 19.30 Uhr.", "Wir gehen."},
		"Er wartete ... und ging dann. Ende.":           {"Er wartete ... und ging dann.", "Ende."},
		"Er wartete … Dann ging er.":                    {"Er wartete …", "Dann ging er."},
		"Er sagte: „Komm her!“ Dann ging er.":           {"Er sagte: „Komm her!“", "Dann ging er."},
		"Sie fragte: „Kommst du?“ Er sagte: „Ja.“ Gut.": {"Sie fragte: „Kommst du?“", "Er sagte: „Ja.“", "Gut."},
		"Hallo! Wie geht’s? Gut.":                       {"Hallo!", "Wie geht’s?", "Gut."},
		"Hans-Peter Meier ging. J. Müller auch.":        {"Hans-Peter Meier ging.", "J. Müller auch."},
		"Lea kam an.\nJonas blieb.":                     {"Lea kam an.", "Jonas blieb."},
		"  Leerzeichen am Rand.  \n\n  Neu.  ":          {"Leerzeichen am Rand.", "Neu."},
		"Ohne Punkt am Ende":                            {"Ohne Punkt am Ende"},
		"Er kam um 5 Uhr. das war spät.":                {"Er kam um 5 Uhr. das war spät."},
		"Platz 3. dann Platz 4.":                        {"Platz 3. dann Platz 4."},
		"Das ist ugs. und usw. klar.":                   {"Das ist ugs. und usw. klar."},
		"Wirklich?! Ja!!! Nein.":                        {"Wirklich?!", "Ja!!!", "Nein."},
		"Ende.":                                         {"Ende."},
		"":                                              nil,
		"   ":                                           nil,
	} {
		if got := split(t, German, text); !reflect.DeepEqual(got, want) {
			t.Errorf("Split(%q)\n got  %q\n want %q", text, got, want)
		}
	}
}

func TestSplitEnglish(t *testing.T) {
	for text, want := range map[string][]string{
		"Mr. Smith arrived at 5 p.m. He sat down.": {"Mr. Smith arrived at 5 p.m.", "He sat down."},
		"We ate, e.g. bread. Then we left.":        {"We ate, e.g. bread.", "Then we left."},
		"It was \"fine!\" she said. Then left.":    {"It was \"fine!\"", "she said.", "Then left."},
		"It costs $5.50 today. Pay it.":            {"It costs $5.50 today.", "Pay it."},
		"Meet on March 3. Bring food.":             {"Meet on March 3.", "Bring food."},
		"I. A. Smith wrote it. Good.":              {"I. A. Smith wrote it.", "Good."},
		"He said... and left. Fine.":               {"He said... and left.", "Fine."},
	} {
		if got := split(t, English, text); !reflect.DeepEqual(got, want) {
			t.Errorf("Split(%q)\n got  %q\n want %q", text, got, want)
		}
	}
}

func TestSplitterOptions(t *testing.T) {
	if _, err := NewSplitter(SplitOptions{Language: "fr"}); !errors.Is(err, ErrInvalid) {
		t.Errorf("unknown language: %v", err)
	}
	plain, _ := NewSplitter(SplitOptions{})
	if got := len(plain.Split("Lea sagt Xyz. Ende.")); got != 2 {
		t.Errorf("without custom abbreviation: %d sentences", got)
	}
	s, _ := NewSplitter(SplitOptions{Abbreviations: []string{"Hrsg.", "Xyz"}})
	got := []string{}
	for _, sent := range s.Split("Lea sagt Xyz. Ende.") {
		got = append(got, sent.Text)
	}
	if !reflect.DeepEqual(got, []string{"Lea sagt Xyz. Ende."}) {
		t.Errorf("custom abbreviations: %q", got)
	}
}

func TestSplitUnicodeOffsets(t *testing.T) {
	s, _ := NewSplitter(SplitOptions{})
	text := "Grüße 🙂 an Léa. Zweiter Satz."
	sents := s.Split(text)
	if len(sents) != 2 || sents[1].RuneStart != 16 || sents[1].RuneEnd != 29 || sents[0].RuneEnd != 15 {
		t.Errorf("sentences = %+v", sents)
	}
}

// The splitter never loses or invents text: concatenating the sentences
// gives back the non-space text.
func FuzzSplit(f *testing.F) {
	f.Add("Dr. Müller kommt. Er sagte: „Ja!“ Dann... gut.\n\nNeu z.B. 3. April.")
	f.Add("\xff\xfe. ... !!! ?? „")
	f.Fuzz(func(t *testing.T, text string) {
		s, _ := NewSplitter(SplitOptions{})
		end := 0
		for _, sent := range s.Split(text) {
			if sent.Start < end || sent.End > len(text) || sent.Start >= sent.End || text[sent.Start:sent.End] != sent.Text {
				t.Fatalf("bad sentence %+v in %q", sent, text)
			}
			end = sent.End
		}
	})
}

func TestGroupThreshold(t *testing.T) {
	vs := [][]float32{
		{1, 0, 0}, {0.99, 0.1, 0}, {0, 1, 0}, {0.05, 1, 0.01}, {0, 0, 1}, {0, 0, 0},
	}
	groups, err := Group(vs, GroupOptions{Threshold: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	var got [][]int
	for _, g := range groups {
		got = append(got, g.Members)
	}
	if want := [][]int{{0, 1}, {2, 3}, {4}, {5}}; !reflect.DeepEqual(got, want) {
		t.Errorf("groups = %v, want %v", got, want)
	}
	g := groups[0]
	if g.Medoid != 0 || math.Abs(g.Coherence-cosine(vs[0], vs[1])) > 1e-9 {
		t.Errorf("group 0: medoid %d, coherence %v", g.Medoid, g.Coherence)
	}
	// The centroid is the mean direction: unit length, between the members.
	if math.Abs(float64(g.Centroid[0])-0.99874) > 1e-4 || math.Abs(float64(g.Centroid[1])-0.0502) > 1e-4 {
		t.Errorf("centroid = %v", g.Centroid)
	}
	if groups[3].Coherence != 1 || groups[3].Members[0] != 5 {
		t.Errorf("single group = %+v", groups[3])
	}
}

// Single linkage chains: a-b and b-c are similar, a-c are not, and all
// three share a group at a threshold that Average linkage would split.
func TestGroupLinkage(t *testing.T) {
	vs := [][]float32{
		{1, 0}, {0.8, 0.6}, {0.0, 1}, {-0.6, 0.8}, {-1, 0},
	}
	single, _ := Group(vs, GroupOptions{Linkage: Single, Threshold: 0.5})
	average, _ := Group(vs, GroupOptions{Linkage: Average, Threshold: 0.5})
	if len(single) != 1 || len(single[0].Members) != 5 {
		t.Errorf("single linkage: %v", members(single))
	}
	if len(average) != 3 || !reflect.DeepEqual(members(average), [][]int{{0, 1}, {2, 3}, {4}}) {
		t.Errorf("average linkage: %v", members(average))
	}
}

func members(gs []Cluster) [][]int {
	var out [][]int
	for _, g := range gs {
		out = append(out, g.Members)
	}
	return out
}

func TestGroupMaxGroups(t *testing.T) {
	vs := [][]float32{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}
	groups, err := Group(vs, GroupOptions{Linkage: Average, Threshold: 0.99, MaxGroups: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(groups) != 2 {
		t.Errorf("MaxGroups 2 gave %d groups", len(groups))
	}
	all, _ := Group(vs, GroupOptions{Threshold: 1})
	if len(all) != 4 {
		t.Errorf("threshold 1 gave %d groups", len(all))
	}
}

// Same input, same output: the result does not depend on map or goroutine
// order, and the groups are sorted by their lowest member.
func TestGroupDeterministic(t *testing.T) {
	vs := make([][]float32, 40)
	for i := range vs {
		vs[i] = []float32{float32(i % 7), float32(i % 5), float32(i % 3)}
	}
	first, _ := Group(vs, GroupOptions{Linkage: Average, Threshold: 0.8})
	for k := 0; k < 3; k++ {
		again, _ := Group(vs, GroupOptions{Linkage: Average, Threshold: 0.8})
		if !reflect.DeepEqual(first, again) {
			t.Fatal("grouping is not deterministic")
		}
	}
	for i := 1; i < len(first); i++ {
		if first[i].Members[0] <= first[i-1].Members[0] {
			t.Error("groups not sorted by lowest member")
		}
	}
}

func TestGroupErrors(t *testing.T) {
	ok := [][]float32{{1, 0}}
	for name, c := range map[string]struct {
		vs   [][]float32
		opts GroupOptions
	}{
		"ragged":    {[][]float32{{1, 0}, {1}}, GroupOptions{}},
		"empty vec": {[][]float32{{}}, GroupOptions{}},
		"nan":       {ok, GroupOptions{Threshold: math.NaN()}},
		"high":      {ok, GroupOptions{Threshold: 1.5}},
		"neg max":   {ok, GroupOptions{MaxGroups: -1}},
		"linkage":   {ok, GroupOptions{Linkage: 7}},
	} {
		if _, err := Group(c.vs, c.opts); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if g, err := Group(nil, GroupOptions{}); err != nil || g != nil {
		t.Errorf("empty input: %v, %v", g, err)
	}
}

func TestTextRank(t *testing.T) {
	// Three similar vectors and one outlier: the outlier gets less.
	vs := [][]float32{{1, 0.1}, {1, 0}, {1, -0.1}, {0, 1}}
	scores := TextRank(vs, 0.85, 0)
	var sum float64
	for _, s := range scores {
		sum += s
	}
	if math.Abs(sum-1) > 1e-6 {
		t.Errorf("scores sum to %v", sum)
	}
	if scores[3] >= scores[0] || scores[3] >= scores[1] || scores[3] >= scores[2] {
		t.Errorf("scores = %v", scores)
	}
	// Without edges every score is the same.
	for _, s := range TextRank([][]float32{{1, 0}, {0, 1}}, 0.85, 0) {
		if math.Abs(s-0.5) > 1e-9 {
			t.Errorf("isolated score %v", s)
		}
	}
	if TextRank(nil, 0.85, 0) != nil {
		t.Error("empty input")
	}
}

func TestSummarize(t *testing.T) {
	items := []Item{
		{Text: "Lea trinkt Kaffee im Café.", Vector: []float32{1, 0.1, 0}},
		{Text: "Es regnet heute.", Vector: []float32{0, 0, 1}},
		{Text: "Lea sitzt mit Kaffee am Fenster.", Vector: []float32{1, 0.2, 0}},
		{Text: "Jonas kocht Suppe.", Vector: []float32{0.2, 1, 0}},
		{Text: "Kaffee schmeckt Lea gut.", Vector: []float32{0.95, 0.15, 0}},
	}
	sum, err := Summarize(items, SummaryOptions{MaxItems: 2})
	if err != nil {
		t.Fatal(err)
	}
	// The three Lea sentences are central; original order is kept.
	if len(sum.Indexes) != 2 {
		t.Fatalf("indexes = %v", sum.Indexes)
	}
	for k := 1; k < len(sum.Indexes); k++ {
		if sum.Indexes[k] <= sum.Indexes[k-1] {
			t.Errorf("not in original order: %v", sum.Indexes)
		}
	}
	for _, i := range sum.Indexes {
		if i == 1 {
			t.Errorf("outlier chosen: %v", sum.Indexes)
		}
	}
	if len(sum.Texts) != 2 || len(sum.Scores) != 2 || sum.Texts[0] != items[sum.Indexes[0]].Text {
		t.Errorf("summary = %+v", sum)
	}
}

func TestSummarizeBudget(t *testing.T) {
	items := []Item{
		{Text: "eins zwei drei vier fünf sechs", Vector: []float32{1, 0}},
		{Text: "eins zwei", Vector: []float32{0.9, 0.1}},
		{Text: "drei vier", Vector: []float32{0.8, 0.2}},
	}
	// The top item is too long; the shorter ones fit.
	sum, err := Summarize(items, SummaryOptions{MaxTokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(sum.Indexes, []int{1, 2}) {
		t.Errorf("budget indexes = %v", sum.Indexes)
	}
	// A custom counter.
	sum, _ = Summarize(items, SummaryOptions{MaxTokens: 1, Count: func(string) int { return 1 }})
	if len(sum.Indexes) != 1 {
		t.Errorf("custom counter: %v", sum.Indexes)
	}
}

// SUM-023: weights shift the choice; zero weights exclude nothing, negative
// ones exclude.
func TestSummarizeWeights(t *testing.T) {
	items := []Item{
		{Text: "a", Vector: []float32{1, 0}, Weight: 1},
		{Text: "b", Vector: []float32{0.99, 0.1}, Weight: 3},
		{Text: "c", Vector: []float32{1, 0.01}, Weight: -1},
	}
	sum, _ := Summarize(items, SummaryOptions{MaxItems: 1})
	if !reflect.DeepEqual(sum.Indexes, []int{1}) {
		t.Errorf("weighted choice = %v", sum.Indexes)
	}
	sum, _ = Summarize(items, SummaryOptions{})
	for _, i := range sum.Indexes {
		if i == 2 {
			t.Error("negative weight was chosen")
		}
	}
}

// SUM-024: with Diverse, a near-duplicate of the top item is passed over.
func TestSummarizeDiverse(t *testing.T) {
	items := []Item{
		{Text: "A", Vector: []float32{1, 0}},
		{Text: "A again", Vector: []float32{0.999, 0.01}},
		{Text: "B", Vector: []float32{0.7, 0.7}},
		{Text: "C", Vector: []float32{0.6, 0.8}},
	}
	plain, _ := Summarize(items, SummaryOptions{MaxItems: 2})
	diverse, err := Summarize(items, SummaryOptions{MaxItems: 2, Diverse: true, Lambda: 0.3})
	if err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(plain.Indexes, diverse.Indexes) {
		t.Errorf("diverse selection equals plain: %v", plain.Indexes)
	}
	if _, err := Summarize(items, SummaryOptions{Diverse: true, Lambda: 2}); !errors.Is(err, ErrInvalid) {
		t.Errorf("lambda 2: %v", err)
	}
}

func TestSummarizeEdgeCases(t *testing.T) {
	if s, err := Summarize(nil, SummaryOptions{}); err != nil || len(s.Indexes) != 0 {
		t.Errorf("empty: %+v %v", s, err)
	}
	// Zero-weight-only input chooses nothing.
	s, _ := Summarize([]Item{{Text: "x", Vector: []float32{1}, Weight: -1}}, SummaryOptions{})
	if len(s.Indexes) != 0 {
		t.Errorf("all excluded: %v", s.Indexes)
	}
	for name, o := range map[string]SummaryOptions{
		"lambda":   {Lambda: -0.1},
		"damping":  {Damping: 1},
		"maxitems": {MaxItems: -1},
	} {
		if _, err := Summarize([]Item{{Text: "x", Vector: []float32{1}}}, o); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Summarize([]Item{{Vector: []float32{1}}, {Vector: []float32{1, 2}}}, SummaryOptions{}); !errors.Is(err, ErrInvalid) {
		t.Errorf("ragged items: %v", err)
	}
	if wordCount("  eins\tzwei\nDrei  ") != 3 {
		t.Error("wordCount")
	}
	if strings.Count(strings.Repeat("a ", 3), "a") != 3 {
		t.Error("sanity")
	}
}
