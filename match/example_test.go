package match_test

import (
	"fmt"
	"regexp"
	"strconv"
	"time"

	"github.com/breskos/gopher-embed/match"
)

func ExampleGazetteer() {
	g, err := match.NewGazetteer(match.GazetteerOptions{
		TypeOrder: []string{"person", "place"},
		Declined:  []string{"place"}, // "Goldener Hirsch" → "zum Goldenen Hirschen"
	})
	if err != nil {
		panic(err)
	}
	err = g.Add(
		match.Entry{ID: "lea", Type: "person", Name: "Lea Brandt", Variants: []string{"Lea", "Brandt"}},
		match.Entry{ID: "jonas-w", Type: "person", Name: "Jonas Weber", Variants: []string{"Jonas"}},
		match.Entry{ID: "jonas-m", Type: "person", Name: "Jonas Müller", Variants: []string{"Jonas"}},
		match.Entry{ID: "hirsch", Type: "place", Name: "Goldener Hirsch"},
	)
	if err != nil {
		panic(err)
	}
	for _, m := range g.Find("Leas Bruder trifft Jonas' Freundin zum Goldenen Hirschen.") {
		fmt.Printf("%q at %d:", m.Text, m.RuneStart)
		for _, c := range m.Candidates {
			fmt.Printf(" %s (%s)", c.ID, c.Type)
		}
		fmt.Println()
	}
	// Output:
	// "Leas" at 0: lea (person)
	// "Jonas'" at 19: jonas-m (person) jonas-w (person)
	// "Goldenen Hirschen" at 39: hirsch (place)
}

func ExampleGazetteer_fuzzy() {
	g, _ := match.NewGazetteer(match.GazetteerOptions{Fuzzy: true})
	_ = g.Add(match.Entry{ID: "konrad", Type: "person", Name: "Konrad Zimmermann"})
	for _, m := range g.Find("Hast du Konard Zimermann gesehen?") {
		fmt.Printf("%q %s, distance %d\n", m.Text, m.Candidates[0].ID, m.Distance)
	}
	// Output:
	// "Konard Zimermann" konrad, distance 2
}

func ExampleExtractor() {
	e, err := match.NewExtractor(match.ExtractorOptions{})
	if err != nil {
		panic(err)
	}
	ref := time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC) // a Friday
	text := "Nächsten Freitag um halb acht im Café, Tisch für zwölf Euro fünfzig, Tel. 030 1234567."
	for _, v := range e.Extract(text, ref) {
		switch v.Kind {
		case match.KindDate:
			fmt.Println(v.Kind, v.Text, v.Date.Format(time.DateOnly))
		case match.KindTime:
			fmt.Println(v.Kind, v.Text, v.Minutes) // all readings
		case match.KindMoney:
			fmt.Println(v.Kind, v.Text, v.Cents, v.Currency)
		case match.KindPhone:
			fmt.Println(v.Kind, v.Text, v.Phone)
		}
	}
	// Output:
	// date Nächsten Freitag 2026-12-04
	// time um halb acht [450 1170]
	// money zwölf Euro fünfzig 1250 EUR
	// phone 030 1234567 +49301234567
}

func ExampleExtractor_customPattern() {
	room := match.Pattern{
		Kind:   "room",
		Regexp: regexp.MustCompile(`Zimmer (\d+)`),
		Convert: func(groups []string) (any, bool) {
			n, err := strconv.Atoi(groups[1])
			return n, err == nil
		},
	}
	e, _ := match.NewExtractor(match.ExtractorOptions{Patterns: []match.Pattern{room}})
	for _, v := range e.Extract("Lea wohnt in Zimmer 12.", time.Time{}) {
		fmt.Println(v.Kind, v.Custom)
	}
	// Output:
	// room 12
}

func ExampleColognePhonetic() {
	fmt.Println(match.ColognePhonetic("Meier"), match.ColognePhonetic("Mayer"), match.ColognePhonetic("Müller"))
	// Output:
	// 67 67 657
}
