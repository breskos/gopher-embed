package match

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"reflect"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"
)

func newGaz(t testing.TB, opts GazetteerOptions, entries ...Entry) *Gazetteer {
	t.Helper()
	g, err := NewGazetteer(opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Add(entries...); err != nil {
		t.Fatal(err)
	}
	return g
}

func texts(ms []Match) []string {
	var out []string
	for _, m := range ms {
		out = append(out, m.Text)
	}
	return out
}

// MAT-004: case, umlauts, ß, accents, hyphens and spaces.
func TestFold(t *testing.T) {
	for in, want := range map[string]string{
		"Müller":            "mueller",
		"MÜLLER":            "mueller",
		"Straße":            "strasse",
		"STRAẞE":            "strasse",
		"Café":              "cafe",
		"Cafe\u0301":        "cafe",
		"Mu\u0308ller":      "mueller",
		"Hans-Peter":        "hans peter",
		"Hans – Peter":      "hans peter",
		"Hans\u00a0Peter":   "hans peter",
		"Jonas’":            "jonas'",
		"Kon\u00adrad":      "konrad",
		"Ærø Łódź Œuvre":    "aero lodz oeuvre",
		"  Lea  ":           "lea",
		"Ελλάδα":            "ελλαδα",
		"\xffLea":           "\ufffdlea",
		"Dr. Jekyll & Hyde": "dr. jekyll & hyde",
	} {
		if got, _ := foldString(in, foldNames); got != want {
			t.Errorf("fold(%q) = %q, want %q", in, got, want)
		}
	}
	if _, ok := foldString(" - ", foldNames); ok {
		t.Error("separators alone fold to a form")
	}
	if got, _ := foldString("a-b  c", foldText); got != "a-b  c" {
		t.Errorf("text mode changed separators: %q", got)
	}
}

// Every folded byte maps back to the original rune it came from.
func TestFoldOffsets(t *testing.T) {
	text := "Ä-ß  é\u0301x"
	var f folded
	fold(&f, text, foldNames)
	if string(f.b) != "ae ss ex" {
		t.Fatalf("folded = %q", f.b)
	}
	want := [][2]int32{{0, 2}, {0, 2}, {2, 3}, {3, 5}, {3, 5}, {5, 7}, {7, 11}, {11, 12}}
	for i := range f.b {
		if got := [2]int32{f.from[i], f.to[i]}; got != want[i] {
			t.Errorf("byte %d (%q): %v, want %v", i, f.b[i], got, want[i])
		}
	}
}

func TestFindBasics(t *testing.T) {
	g := newGaz(t, GazetteerOptions{},
		Entry{ID: "lea", Type: "person", Name: "Lea"},
		Entry{ID: "krone", Type: "place", Name: "Café Krone"},
	)
	cases := map[string][]string{
		"Lea":                    {"Lea"},
		"Leander und Lea.":       {"Lea"},        // MAT-003
		"Lea2 Lea_x (Lea)":       {"Lea", "Lea"}, // digits are word runes; "_" is not
		"KleaLea lea":            {"lea"},
		"im CAFE  krone":         {"CAFE  krone"},
		"Café-Krone":             {"Café-Krone"},
		"CaféKrone":              nil,
		"Caféteria Kronen":       nil,
		"":                       nil,
		"Lea Lea":                {"Lea", "Lea"},
		"Grüße an Léa":           {"Léa"},
		"🙂Lea🙂":                  {"Lea"},
		"Lea's, Leas, Leas'":     {"Lea's", "Leas", "Leas"}, // "'" only after s, x, z
		"Les Leass":              nil,
		"Café Krones Terrasse":   {"Café Krones"},
		"im Café Kronen":         nil, // not declined
		"Lea\u0301":              {"Lea\u0301"},
		"x\u0308Lea":             nil, // ẍ is one letter
		"Lea\u00ad":              {"Lea\u00ad"},
		strings.Repeat("Le", 99): nil,
	}
	for text, want := range cases {
		if got := texts(g.Find(text)); !reflect.DeepEqual(got, want) {
			t.Errorf("Find(%q) = %q, want %q", text, got, want)
		}
	}
}

// Offsets are byte and rune offsets into the original text.
func TestFindOffsets(t *testing.T) {
	g := newGaz(t, GazetteerOptions{}, Entry{ID: "m", Type: "person", Name: "Jürgen Müller"})
	text := "Grüße an JÜRGEN MUELLER und Jürgen Müller!"
	ms := g.Find(text)
	if len(ms) != 2 {
		t.Fatalf("matches = %v", ms)
	}
	for _, m := range ms {
		if text[m.Start:m.End] != m.Text {
			t.Errorf("Text %q != text[%d:%d]", m.Text, m.Start, m.End)
		}
		if got := utf8.RuneCountInString(text[:m.Start]); got != m.RuneStart {
			t.Errorf("RuneStart = %d, want %d", m.RuneStart, got)
		}
		if got := utf8.RuneCountInString(text[:m.End]); got != m.RuneEnd {
			t.Errorf("RuneEnd = %d, want %d", m.RuneEnd, got)
		}
	}
	if ms[0].Text != "JÜRGEN MUELLER" || ms[1].Text != "Jürgen Müller" {
		t.Errorf("texts = %q", texts(ms))
	}
}

// MAT-006 and MAT-007: overlaps and ambiguous names.
func TestOverlapAndAmbiguity(t *testing.T) {
	entries := []Entry{
		{ID: "lea", Type: "person", Name: "Lea Brandt", Variants: []string{"Lea"}},
		{ID: "bm", Type: "place", Name: "Brandt Mkt"},
		{ID: "brandt-ort", Type: "place", Name: "Brandt Markt"},
		{ID: "brandt-p", Type: "person", Name: "Brandt Markt"},
		{ID: "jonas1", Type: "person", Name: "Jonas"},
		{ID: "jonas2", Type: "person", Name: "Jonas"},
		{ID: "ab", Type: "x", Name: "A B"},
		{ID: "bc", Type: "y", Name: "B C"},
	}
	g := newGaz(t, GazetteerOptions{TypeOrder: []string{"y", "person"}}, entries...)
	ms := g.Find("Lea Brandt Mkt")
	// "Lea Brandt" and "Brandt Mkt" have the same length; person is listed
	// in TypeOrder, ort is not.
	if got := texts(ms); !reflect.DeepEqual(got, []string{"Lea Brandt"}) {
		t.Errorf("overlap = %q", got)
	}
	ms = g.Find("Brandt Markt")
	if len(ms) != 1 || len(ms[0].Candidates) != 2 || ms[0].Candidates[0].ID != "brandt-p" || ms[0].Candidates[1].ID != "brandt-ort" {
		t.Errorf("candidates = %+v", ms)
	}
	ms = g.Find("Jonas")
	if len(ms) != 1 || !ms[0].Ambiguous() || ms[0].Candidates[0].ID != "jonas1" {
		t.Errorf("ambiguous = %+v", ms)
	}
	// Same length: type y is listed before x.
	if got := texts(g.Find("A B C")); !reflect.DeepEqual(got, []string{"B C"}) {
		t.Errorf("type order: %q", got)
	}
	// Unlisted types are ordered by name.
	g2 := newGaz(t, GazetteerOptions{}, entries...)
	if got := texts(g2.Find("A B C")); !reflect.DeepEqual(got, []string{"A B"}) {
		t.Errorf("type name order: %q", got)
	}
	// The longest wins regardless of type.
	if got := texts(g.Find("Lea Brandt")); !reflect.DeepEqual(got, []string{"Lea Brandt"}) {
		t.Errorf("longest: %q", got)
	}
}

// An uninflected name beats an inflected one of the same length.
func TestExactBeatsInflected(t *testing.T) {
	g := newGaz(t, GazetteerOptions{Declined: []string{"place"}},
		Entry{ID: "leo", Type: "place", Name: "Leo"},
		Entry{ID: "leon", Type: "person", Name: "Leon"},
	)
	ms := g.Find("Leon und Leos und Leon's")
	var ids []string
	for _, m := range ms {
		ids = append(ids, m.Text+"="+m.Candidates[0].ID)
	}
	if want := []string{"Leon=leon", "Leos=leo", "Leon's=leon"}; !reflect.DeepEqual(ids, want) {
		t.Errorf("got %q, want %q", ids, want)
	}
}

// MAT-005: declined place names.
func TestDeclension(t *testing.T) {
	g := newGaz(t, GazetteerOptions{Declined: []string{"place"}},
		Entry{ID: "h", Type: "place", Name: "Goldener Hirsch"},
		Entry{ID: "m", Type: "place", Name: "Alte Mühle"},
		Entry{ID: "p", Type: "person", Name: "Peter Alt"},
	)
	for text, want := range map[string]string{
		"im Goldenen Hirsch":      "Goldenen Hirsch",
		"des Goldenen Hirsches":   "Goldenen Hirsches",
		"zum goldenen Hirschen":   "goldenen Hirschen",
		"ein Goldenes Hirsch":     "Goldenes Hirsch",
		"zur Alten Mühle":         "Alten Mühle",
		"der Alten Mühlen":        "Alten Mühlen",
		"mit Petern Alt":          "",
		"mit Peter Alten":         "",
		"Golden Hirsch":           "",
		"Goldenener Hirsch":       "",
		"in der Alten-Mühle":      "Alten-Mühle",
		"Goldener Hirschenhausen": "",
	} {
		got := strings.Join(texts(g.Find(text)), "|")
		if got != want {
			t.Errorf("Find(%q) = %q, want %q", text, got, want)
		}
	}
	if forms := g.adjectiveForms("ab cd"); forms != nil {
		t.Errorf("short words declined: %q", forms)
	}
	long := strings.Repeat("goldene ", 4) + "hirsch"
	if forms := g.adjectiveForms(long); forms != nil {
		t.Errorf("%d forms for 4 adjectives, want none (limit)", len(forms))
	}
	if forms := g.adjectiveForms("goldene alte hirsch"); len(forms) != 24 {
		t.Errorf("%d forms, want 24", len(forms))
	}
}

func TestEnglishSuffixes(t *testing.T) {
	g := newGaz(t, GazetteerOptions{Language: English()},
		Entry{ID: "j", Type: "person", Name: "James"}, Entry{ID: "l", Type: "person", Name: "Lea"})
	if got := texts(g.Find("James' car, Lea's dog, Leas cat")); !reflect.DeepEqual(got, []string{"James'", "Lea's"}) {
		t.Errorf("got %q", got)
	}
}

// MAT-008: entries change at run time; readers are never blocked.
func TestAddRemove(t *testing.T) {
	g := newGaz(t, GazetteerOptions{})
	if g.Find("Lea") != nil || g.Len() != 0 {
		t.Fatal("empty gazetteer found something")
	}
	if err := g.Add(Entry{ID: "lea", Type: "person", Name: "Lea"}); err != nil {
		t.Fatal(err)
	}
	if got := texts(g.Find("Lea und Mia")); !reflect.DeepEqual(got, []string{"Lea"}) {
		t.Errorf("got %q", got)
	}
	// Replacing an entry by ID.
	if err := g.Add(Entry{ID: "lea", Type: "person", Name: "Mia", Variants: []string{"Mi"}}); err != nil {
		t.Fatal(err)
	}
	if got := texts(g.Find("Lea und Mia")); !reflect.DeepEqual(got, []string{"Mia"}) {
		t.Errorf("after replace: %q", got)
	}
	e, ok := g.Get("lea")
	if !ok || e.Name != "Mia" || !reflect.DeepEqual(e.Variants, []string{"Mi"}) {
		t.Errorf("Get = %+v, %v", e, ok)
	}
	e.Variants[0] = "changed"
	if e2, _ := g.Get("lea"); e2.Variants[0] != "Mi" {
		t.Error("Get returned shared variants")
	}
	if _, ok := g.Get("nobody"); ok {
		t.Error("Get found a missing entry")
	}
	if n := g.Remove("lea", "nobody"); n != 1 || g.Len() != 0 || g.Find("Mia") != nil {
		t.Errorf("Remove = %d, Len = %d", n, g.Len())
	}
	if n := g.Remove("lea"); n != 0 {
		t.Errorf("second Remove = %d", n)
	}
}

func TestAddInvalid(t *testing.T) {
	g := newGaz(t, GazetteerOptions{}, Entry{ID: "a", Name: "A"})
	for _, bad := range []Entry{
		{Name: "x"},
		{ID: "b", Name: " - "},
		{ID: "b", Name: "x", Variants: []string{""}},
	} {
		if err := g.Add(Entry{ID: "ok", Name: "ok"}, bad); !errors.Is(err, ErrInvalid) {
			t.Errorf("Add(%+v) = %v", bad, err)
		}
	}
	if g.Len() != 1 {
		t.Errorf("invalid Add changed the gazetteer: %d entries", g.Len())
	}
	if _, err := NewGazetteer(GazetteerOptions{Language: &Language{DateOrder: "YMD"}}); !errors.Is(err, ErrInvalid) {
		t.Errorf("bad language: %v", err)
	}
}

func TestConcurrentFindAndAdd(t *testing.T) {
	g := newGaz(t, GazetteerOptions{Fuzzy: true}, Entry{ID: "lea", Name: "Lea"})
	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				ms := g.Find("Lea trifft Person7 und Person12.")
				if len(ms) == 0 || ms[0].Text != "Lea" {
					t.Errorf("reader saw %v", ms)
					return
				}
			}
		}()
	}
	for i := 0; i < 50; i++ {
		if err := g.Add(Entry{ID: fmt.Sprint("p", i), Name: fmt.Sprint("Person", i)}); err != nil {
			t.Fatal(err)
		}
		if i%3 == 0 {
			g.Remove(fmt.Sprint("p", i-1))
		}
	}
	wg.Wait()
}

// MAT-010 and MAT-011.
func TestFuzzy(t *testing.T) {
	entries := []Entry{
		{ID: "lea", Type: "person", Name: "Lea"},
		{ID: "konrad", Type: "person", Name: "Konrad"},
		{ID: "schulze", Type: "person", Name: "Wilhelmine Schulze"},
	}
	g := newGaz(t, GazetteerOptions{Fuzzy: true}, entries...)
	for text, want := range map[string]string{
		"Lia":                        "",          // 3 runes: no error allowed
		"Konard":                     "Konard/1",  // transposition
		"Konradd":                    "Konradd/1", // insertion
		"Konrd":                      "Konrd/1",   // deletion
		"Kxnrxd":                     "",          // two errors in 6 runes
		"Wilhelmina Schultze":        "Wilhelmina Schultze/2",
		"Konrad":                     "Konrad/0",
		"Konradstraße":               "", // the word goes on
		"Konard und Lea":             "Konard/1|Lea/0",
		"Wilhelmine Schulze Konrads": "Wilhelmine Schulze/0|Konrads/0",
	} {
		var got []string
		for _, m := range g.Find(text) {
			got = append(got, fmt.Sprintf("%s/%d", m.Text, m.Distance))
		}
		if s := strings.Join(got, "|"); s != want {
			t.Errorf("Find(%q) = %q, want %q", text, s, want)
		}
	}
	strict := newGaz(t, GazetteerOptions{Fuzzy: true, MaxDistance: func(int) int { return 0 }}, entries...)
	if ms := strict.Find("Konard"); ms != nil {
		t.Errorf("MaxDistance 0 found %v", ms)
	}
	loose := newGaz(t, GazetteerOptions{Fuzzy: true, MaxDistance: func(int) int { return 1 }}, entries...)
	if ms := loose.Find("Lia"); len(ms) != 1 || ms[0].Distance != 1 {
		t.Errorf("MaxDistance 1: %v", ms)
	}
	plain := newGaz(t, GazetteerOptions{}, entries...)
	if ms := plain.Find("Konard"); ms != nil {
		t.Errorf("fuzzy off found %v", ms)
	}
}

// MAT-012.
func TestPhonetic(t *testing.T) {
	g := newGaz(t, GazetteerOptions{Phonetic: true},
		Entry{ID: "meier", Type: "person", Name: "Hans Meier"},
		Entry{ID: "fischer", Type: "person", Name: "Fischer"},
		Entry{ID: "jonas", Type: "person", Name: "Jonas"},
	)
	for text, want := range map[string]string{
		"Hans Mayer kam.":    "Hans Mayer",
		"Herr Vischer":       "Vischer",
		"Hans Meier":         "Hans Meier",
		"ins Haus":           "",
		"Hans, Mayer":        "",
		"Fischerei":          "",
		"Jonas und Jonnas":   "Jonas|Jonnas",
		"Hans Meyer-Fischer": "Hans Meyer|Fischer",
	} {
		var got []string
		for _, m := range g.Find(text) {
			if m.Phonetic != (m.Distance > 0) {
				t.Errorf("%q: Phonetic %v with distance %d", m.Text, m.Phonetic, m.Distance)
			}
			got = append(got, m.Text)
		}
		if s := strings.Join(got, "|"); s != want {
			t.Errorf("Find(%q) = %q, want %q", text, s, want)
		}
	}
}

func TestColognePhonetic(t *testing.T) {
	for in, want := range map[string]string{
		"Müller-Lüdenscheidt": "65752682",
		"Breschnew":           "17863",
		"Wikipedia":           "3412",
		"Meier":               "67",
		"Mayer":               "67",
		"Maier":               "67",
		"Meyer":               "67",
		"Fischer":             "387",
		"Vischer":             "387",
		"Christoph":           "47823",
		"Xaver":               "4837",
		"Philipp":             "351",
		"Cäsar":               "887",
		"Acht":                "042",
		"Matz":                "68",
		"Dexter":              "24827",
		"Ochs":                "048",
		"Lea":                 "5",
		"":                    "",
		"123":                 "",
		"Hannah":              "06",
	} {
		if got := ColognePhonetic(in); got != want {
			t.Errorf("ColognePhonetic(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestDistance(t *testing.T) {
	for _, c := range []struct {
		a, b string
		d    int
	}{
		{"", "", 0}, {"a", "", 1}, {"", "abc", 3}, {"konrad", "konard", 1}, {"ab", "ba", 1},
		{"kitten", "sitting", 3}, {"ca", "abc", 3}, {"müller", "muller", 1}, {"lea", "lea", 0},
	} {
		if got := Distance(c.a, c.b); got != c.d {
			t.Errorf("Distance(%q, %q) = %d, want %d", c.a, c.b, got, c.d)
		}
		if got := Distance(c.b, c.a); got != c.d {
			t.Errorf("Distance(%q, %q) = %d, want %d", c.b, c.a, got, c.d)
		}
	}
}

func TestDefaultMaxDistance(t *testing.T) {
	for n, want := range map[int]int{0: 0, 4: 0, 5: 1, 8: 1, 9: 2, 40: 2} {
		if got := DefaultMaxDistance(n); got != want {
			t.Errorf("DefaultMaxDistance(%d) = %d, want %d", n, got, want)
		}
	}
}

// Matches are ordered, do not overlap and point into the text.
func checkMatches(t *testing.T, text string, ms []Match) {
	t.Helper()
	end := 0
	for _, m := range ms {
		if m.Start < end || m.End <= m.Start || m.End > len(text) || text[m.Start:m.End] != m.Text {
			t.Fatalf("bad match %+v in %q", m, text)
		}
		if utf8.RuneCountInString(text[:m.Start]) != m.RuneStart || utf8.RuneCountInString(text[:m.End]) != m.RuneEnd {
			t.Fatalf("bad rune offsets %+v in %q", m, text)
		}
		if len(m.Candidates) == 0 {
			t.Fatalf("match without candidates: %+v", m)
		}
		end = m.End
	}
}

func FuzzFind(f *testing.F) {
	entries := loadEntries(f)
	g := newGaz(f, GazetteerOptions{Declined: []string{"place"}, Fuzzy: true, Phonetic: true}, entries...)
	for _, l := range loadCorpus(f) {
		f.Add(l.Text)
	}
	f.Add("Lea\u0301\u0308 Jonas'' Hans--Peter\xff\xfe Mu\u0308ller")
	f.Fuzz(func(t *testing.T, text string) {
		checkMatches(t, text, g.Find(text))
	})
}

// The trie search with its band and pruning finds exactly what comparing
// every word window with every pattern finds.
func TestFuzzyMatchesBruteForce(t *testing.T) {
	entries := benchEntries(300)
	g := newGaz(t, GazetteerOptions{Fuzzy: true}, entries...)
	s := g.cur.Load()
	r := rand.New(rand.NewPCG(1, 2))
	words := []string{"lea", "brandt", "brnadt", "jonas", "jonsa", "weber", "webber", "schulze", "schulz",
		"zimmermann", "zimermann", "und", "im", "cafe", "mueller", "muller", "hofmann", "hoffman", "greta"}
	total := 0
	for iter := 0; iter < 300; iter++ {
		n := 1 + r.IntN(6)
		parts := make([]string, n)
		for i := range parts {
			parts[i] = words[r.IntN(len(words))]
		}
		text := strings.Join(parts, " ")
		sc := &findScratch{}
		fold(&sc.f, text, foldNames)
		for i, rr := range string(sc.f.b) {
			sc.rs = append(sc.rs, rr)
			sc.ro = append(sc.ro, i)
		}
		sc.ro = append(sc.ro, len(sc.f.b))
		got := map[[4]int]bool{}
		for _, h := range g.fuzzyHits(s, sc, nil) {
			got[[4]int{h.start, h.end, int(h.pat), h.dist}] = true
		}
		want := map[[4]int]bool{}
		rs := sc.rs
		for st := range rs {
			if !isWordRune(rs[st]) || (st > 0 && isWordRune(rs[st-1])) {
				continue
			}
			for p, pat := range s.pats {
				limit := g.maxDist(pat.runes)
				if limit == 0 || !pat.startWord {
					continue
				}
				bestJ, bestD := -1, limit+1
				for j := 1; st+j <= len(rs); j++ {
					if st+j < len(rs) && isWordRune(rs[st+j]) {
						continue
					}
					d := Distance(string(rs[st:st+j]), pat.s)
					if d <= limit && (d < bestD || (d == bestD && abs(j-pat.runes) < abs(bestJ-pat.runes))) {
						bestJ, bestD = j, d
					}
				}
				if bestJ > 0 && bestD > 0 {
					want[[4]int{sc.ro[st], sc.ro[st+bestJ], p, bestD}] = true
				}
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%q:\n got  %v\n want %v", text, got, want)
		}
		total += len(want)
	}
	if total < 100 {
		t.Errorf("only %d fuzzy hits; the test checks too little", total)
	}
}
