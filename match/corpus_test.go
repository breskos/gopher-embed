package match

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

// The corpus (MAT-031) lists sentences with the names and values expected
// in them; testdata/match/entries.json holds the names.
var corpusRef = time.Date(2026, 11, 27, 15, 0, 0, 0, time.UTC) // a Friday

type corpusLine struct {
	ID      string
	Lang    string
	Fuzzy   bool
	Text    string
	Matches []struct {
		Text     string
		IDs      []string
		Distance int
	}
	Values []struct {
		Kind     Kind
		Text     string
		Number   float64
		Cents    int64
		Currency string
		Minutes  []int
		Date     string
		Phone    string
	}
}

func loadEntries(t testing.TB) []Entry {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "testdata", "match", "entries.json"))
	if err != nil {
		t.Fatal(err)
	}
	var entries []Entry
	if err := json.Unmarshal(data, &entries); err != nil {
		t.Fatal(err)
	}
	return entries
}

func loadCorpus(t testing.TB) []corpusLine {
	t.Helper()
	f, err := os.Open(filepath.Join("..", "testdata", "match", "corpus.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var lines []corpusLine
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var l corpusLine
		if err := json.Unmarshal(sc.Bytes(), &l); err != nil {
			t.Fatalf("%s: %v", sc.Text(), err)
		}
		lines = append(lines, l)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return lines
}

func corpusGazetteer(t testing.TB, l *Language, fuzzy bool) *Gazetteer {
	g, err := NewGazetteer(GazetteerOptions{
		Language:  l,
		TypeOrder: []string{"person", "business", "place"},
		Declined:  []string{"business", "place"},
		Fuzzy:     fuzzy,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Add(loadEntries(t)...); err != nil {
		t.Fatal(err)
	}
	return g
}

func TestCorpus(t *testing.T) {
	langs := map[string]*Language{"": German(), "de": German(), "en": English()}
	for _, line := range loadCorpus(t) {
		t.Run(line.ID, func(t *testing.T) {
			l := langs[line.Lang]
			g := corpusGazetteer(t, l, line.Fuzzy)
			var gotM []string
			for _, m := range g.Find(line.Text) {
				ids := make([]string, len(m.Candidates))
				for i, c := range m.Candidates {
					ids[i] = c.ID
				}
				gotM = append(gotM, fmt.Sprintf("%q %v d=%d", m.Text, ids, m.Distance))
			}
			var wantM []string
			for _, m := range line.Matches {
				wantM = append(wantM, fmt.Sprintf("%q %v d=%d", m.Text, m.IDs, m.Distance))
			}
			if !reflect.DeepEqual(gotM, wantM) {
				t.Errorf("%s\nmatches:\n got  %q\n want %q", line.Text, gotM, wantM)
			}

			e, err := NewExtractor(ExtractorOptions{Language: l})
			if err != nil {
				t.Fatal(err)
			}
			var gotV, wantV []string
			for _, v := range e.Extract(line.Text, corpusRef) {
				gotV = append(gotV, describeValue(v.Kind, v.Text, v.Number, v.Cents, v.Currency, v.Minutes, v.Date.Format(time.DateOnly), v.Phone))
			}
			for _, v := range line.Values {
				date := "0001-01-01"
				if v.Date != "" {
					date = v.Date
				}
				num := v.Number
				if v.Kind == KindMoney {
					num = float64(v.Cents) / 100
				}
				wantV = append(wantV, describeValue(v.Kind, v.Text, num, v.Cents, v.Currency, v.Minutes, date, v.Phone))
			}
			if !reflect.DeepEqual(gotV, wantV) {
				t.Errorf("%s\nvalues:\n got  %q\n want %q", line.Text, gotV, wantV)
			}
		})
	}
}

func describeValue(k Kind, text string, n float64, cents int64, cur string, min []int, date, phone string) string {
	return fmt.Sprintf("%s %q n=%v c=%d%s m=%v d=%s p=%s", k, text, n, cents, cur, min, date, phone)
}
