package match

import (
	"fmt"
	"strings"
	"testing"
)

// benchEntries returns n entries: persons with first name, last name and
// both as variants, and places.
func benchEntries(n int) []Entry {
	first := []string{"Lea", "Jonas", "Mia", "Paul", "Emma", "Ben", "Hanna", "Felix", "Sophie", "Lukas",
		"Marie", "Leon", "Clara", "Noah", "Greta", "Elias", "Ida", "Anton", "Frieda", "Karl"}
	last := []string{"Brandt", "Weber", "Müller", "Schulze", "Fischer", "Wagner", "Becker", "Hoffmann",
		"Koch", "Richter", "Klein", "Wolf", "Schröder", "Neumann", "Schwarz", "Zimmermann", "Braun",
		"Krüger", "Hofmann", "Hartmann", "Lange", "Schmitt", "Werner", "Krause", "Meier"}
	places := []string{"Café", "Gasthaus", "Bäckerei", "Apotheke", "Schmiede", "Mühle", "Brunnen", "Kirche"}
	var out []Entry
	for i := 0; len(out) < n; i++ {
		if i%5 == 4 {
			out = append(out, Entry{ID: fmt.Sprint("o", i), Type: "place",
				Name: places[i%len(places)] + " " + last[(i/3)%len(last)] + fmt.Sprint(i)})
			continue
		}
		f, l := first[i%len(first)], last[(i/len(first))%len(last)]
		out = append(out, Entry{ID: fmt.Sprint("p", i), Type: "person",
			Name: f + " " + l + fmt.Sprint(i/500), Variants: []string{f, l}})
	}
	return out
}

// benchSentence has 30 words and a few names.
const benchSentence = "Gestern Abend saß Lea Brandt mit Jonas im Gasthaus und erzählte, dass Greta Schulze " +
	"seit Wochen nicht mehr in der Bäckerei war, weil sie mit Paul nach Hamburg gezogen ist."

// MAT-032: 1,000 entries, a sentence of 30 words, under 10 µs (Apple M1).
func BenchmarkFind(b *testing.B) {
	if n := len(strings.Fields(benchSentence)); n != 30 {
		b.Fatalf("sentence has %d words", n)
	}
	for _, c := range []struct {
		name string
		opts GazetteerOptions
	}{
		{"exact", GazetteerOptions{Declined: []string{"place"}}},
		{"fuzzy", GazetteerOptions{Declined: []string{"place"}, Fuzzy: true}},
		{"phonetic", GazetteerOptions{Declined: []string{"place"}, Phonetic: true}},
	} {
		b.Run(c.name, func(b *testing.B) {
			g := newGaz(b, c.opts, benchEntries(1000)...)
			if len(g.Find(benchSentence)) == 0 {
				b.Fatal("no matches")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				g.Find(benchSentence)
			}
		})
	}
}

func BenchmarkAdd1000(b *testing.B) {
	entries := benchEntries(1000)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		g, _ := NewGazetteer(GazetteerOptions{Declined: []string{"place"}})
		if err := g.Add(entries...); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkExtract(b *testing.B) {
	e := newExt(b, ExtractorOptions{})
	text := "Am 3.4.2026 um halb acht treffen wir uns, ruf 030 1234567 an, das Essen kostet 12,50 € für zwei Leute."
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		e.Extract(text, corpusRef)
	}
}
