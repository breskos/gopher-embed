package match

import (
	"errors"
	"fmt"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func newExt(t testing.TB, opts ExtractorOptions) *Extractor {
	t.Helper()
	e, err := NewExtractor(opts)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// show renders values compactly for table tests.
func show(vs []Value) string {
	var out []string
	for _, v := range vs {
		s := string(v.Kind) + " " + v.Text + " ="
		switch v.Kind {
		case KindNumber:
			s += " " + strconv.FormatFloat(v.Number, 'g', -1, 64)
		case KindMoney:
			s += fmt.Sprintf(" %d %s", v.Cents, v.Currency)
		case KindTime:
			for _, m := range v.Minutes {
				s += fmt.Sprintf(" %02d:%02d", m/60, m%60)
			}
		case KindDate:
			s += " " + v.Date.Format(time.DateOnly)
		case KindPhone:
			s += " " + v.Phone
		default:
			s += fmt.Sprintf(" %v", v.Custom)
		}
		out = append(out, s)
	}
	return strings.Join(out, " | ")
}

func checkExtract(t *testing.T, e *Extractor, cases map[string]string) {
	t.Helper()
	for text, want := range cases {
		if got := show(e.Extract(text, corpusRef)); got != want {
			t.Errorf("Extract(%q)\n got  %s\n want %s", text, got, want)
		}
	}
}

func TestGermanNumbers(t *testing.T) {
	for w, want := range map[string]int64{
		"null": 0, "eins": 1, "zwo": 2, "zwölf": 12, "sechzehn": 16, "siebzehn": 17, "einundzwanzig": 21,
		"neunundneunzig": 99, "hundert": 100, "einhundert": 100, "hunderteins": 101,
		"hundertundzwanzig": 120, "zweihundertdreiundvierzig": 243, "tausend": 1000,
		"eintausendzweihundert": 1200, "dreihunderttausend": 300000,
		"neunhundertneunundneunzigtausendneunhundertneunundneunzig": 999999, "dreißig": 30,
	} {
		f, _ := foldString(w, foldText)
		v, n := parseGermanNumber([]string{f})
		if n != 1 || v != want {
			t.Errorf("%s = %d (%d), want %d", w, v, n, want)
		}
	}
	for _, w := range []string{"ein", "eins hundert", "einshundert", "einundeins", "zwanzigund", "und", "hundertx",
		"eineins", "einstausend", "xtausend", "tausendx", "zweiundelf", ""} {
		f, _ := foldString(w, foldText)
		if v, n := parseGermanNumber([]string{f}); n != 0 {
			t.Errorf("%q = %d, want no number", w, v)
		}
	}
	if _, n := parseGermanNumber(nil); n != 0 {
		t.Error("empty input")
	}
}

func TestEnglishNumbers(t *testing.T) {
	for s, want := range map[string]int64{
		"zero": 0, "one": 1, "twelve": 12, "twenty": 20, "twenty - two": 22, "twenty two": 22,
		"one hundred": 100, "one hundred and five": 105, "three hundred twenty": 320,
		"two thousand": 2000, "two thousand and one": 2001, "five thousand three hundred and nine": 5309,
	} {
		v, n := parseEnglishNumber(strings.Fields(s))
		if n != len(strings.Fields(s)) || v != want {
			t.Errorf("%q = %d (%d tokens), want %d", s, v, n, want)
		}
	}
	if v, n := parseEnglishNumber([]string{"hundred"}); n != 0 {
		t.Errorf("hundred alone = %d", v)
	}
	if v, n := parseEnglishNumber([]string{"twenty", "-", "x"}); n != 1 || v != 20 {
		t.Errorf("twenty-x = %d (%d)", v, n)
	}
	if v, n := parseEnglishNumber([]string{"ten", "hundred"}); n != 1 || v != 10 {
		t.Errorf("ten hundred = %d (%d)", v, n)
	}
}

func TestExtractNumbers(t *testing.T) {
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindNumber}}), map[string]string{
		"1.234.567,89 und 12,5":    "number 1.234.567,89 = 1.23456789e+06 | number 12,5 = 12.5",
		"1.23 und 1.2345":          "number 1 = 1 | number 1 = 1",
		"A4 und COVID-19":          "number 19 = 19",
		"ein Haus, eins, zwei":     "number eins = 1 | number zwei = 2",
		"9999999999999999999":      "",
		"0,1234567890123456789":    "",
		"Dreiundzwanzig Elefanten": "number Dreiundzwanzig = 23",
	})
	checkExtract(t, newExt(t, ExtractorOptions{Language: English(), Kinds: []Kind{KindNumber}}), map[string]string{
		"1,234.5 and a dozen": "number 1,234.5 = 1234.5",
		"two hundred cats":    "number two hundred = 200",
	})
}

func TestExtractMoney(t *testing.T) {
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindMoney}}), map[string]string{
		"12,50€ und 12,5 € und 12 EUR":   "money 12,50€ = 1250 EUR | money 12,5 € = 1250 EUR | money 12 EUR = 1200 EUR",
		"€ 12,50 und $3":                 "money € 12,50 = 1250 EUR | money $3 = 300 USD",
		"12,– Euro und 12,-- €":          "money 12,– Euro = 1200 EUR | money 12,-- € = 1200 EUR",
		"12 Euro 50 und 3 Euro 20 Leute": "money 12 Euro 50 = 1250 EUR | money 3 Euro = 300 EUR",
		"ein Euro, fünf Rappen":          "money ein Euro = 100 EUR | money fünf Rappen = 5 CHF",
		"5 Franken und 20 Rappen":        "money 5 Franken und 20 Rappen = 520 CHF",
		"1,5 Cent":                       "",
		"12 Euro und 120 Cent":           "money 12 Euro = 1200 EUR | money 120 Cent = 120 EUR",
		"€":                              "",
		"€ x":                            "",
		"5\n€":                           "",
		"zwölf  Euro":                    "",
		"3 Pfund und 2 Pence":            "money 3 Pfund und 2 Pence = 302 GBP",
	})
	// A game world with its own currency.
	l := German()
	l.Currencies = []Currency{{Code: "TAL", Words: []string{"Taler"}, MinorWords: []string{"Groschen"}, Minor: 12}}
	checkExtract(t, newExt(t, ExtractorOptions{Language: l, Kinds: []Kind{KindMoney}}), map[string]string{
		"3 Taler und 5 Groschen, 2,5 Taler, 10 Euro": "money 3 Taler und 5 Groschen = 41 TAL | money 2,5 Taler = 30 TAL",
	})
}

func TestExtractPhone(t *testing.T) {
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindPhone}}), map[string]string{
		"030/1234567, 0171-1234567":         "phone 030/1234567 = +49301234567 | phone 0171-1234567 = +491711234567",
		"(030) 123 45 67":                   "phone (030) 123 45 67 = +49301234567",
		"0049 30 1234567":                   "phone 0049 30 1234567 = +49301234567",
		"+44 20 7946 0958":                  "phone +44 20 7946 0958 = +442079460958",
		"0 5 10 15 20 25":                   "",
		"03.04.2026 und 08:15":              "",
		"030 12,50":                         "",
		"030 1234567x":                      "",
		"0301234567890123456":               "",
		"(030)":                             "",
		"(030) x":                           "",
		"+49 (0) 30 1234567":                "phone +49 (0) 30 1234567 = +49301234567",
		"+49 (0)x":                          "",
		"Ruf 030 123456\n789 an":            "phone 030 123456 = +4930123456",
		"Nummer 0172 9876543 und 2 Freunde": "phone 0172 9876543 = +491729876543",
	})
	// Without a country code, national numbers stay as written.
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindPhone}, Phone: &PhoneFormat{TrunkPrefix: "0"}}), map[string]string{
		"030 1234567": "phone 030 1234567 = 0301234567",
	})
	// A game world with its own format.
	world := &PhoneFormat{Pattern: regexp.MustCompile(`\b42-\d{4}\b`)}
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindPhone}, Phone: world}), map[string]string{
		"Ruf 42-1337 an, nicht 030 1234567": "phone 42-1337 = 421337",
	})
}

// MAT-022: all readings of a time.
func TestExtractTime(t *testing.T) {
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindTime}}), map[string]string{
		"um sieben":                 "time um sieben = 07:00 19:00",
		"um 7":                      "time um 7 = 07:00 19:00",
		"um 7 Uhr":                  "time um 7 Uhr = 07:00",
		"um sieben Uhr":             "time um sieben Uhr = 07:00 19:00",
		"um 19 Uhr":                 "time um 19 Uhr = 19:00",
		"19 Uhr 30":                 "time 19 Uhr 30 = 19:30",
		"um ein Uhr nachts":         "time um ein Uhr nachts = 01:00",
		"um elf Uhr nachts":         "time um elf Uhr nachts = 23:00",
		"um zwölf Uhr nachts":       "time um zwölf Uhr nachts = 00:00",
		"um zwölf":                  "time um zwölf = 00:00 12:00",
		"um 12 Uhr":                 "time um 12 Uhr = 12:00",
		"halb eins":                 "time halb eins = 00:30 12:30",
		"um halb 8":                 "time um halb 8 = 07:30 19:30",
		"um halb 20 Uhr":            "time um halb 20 = 19:30",
		"fünf nach halb acht":       "time fünf nach halb acht = 07:35 19:35",
		"zehn Minuten nach sieben":  "time zehn Minuten nach sieben = 07:10 19:10",
		"Viertel vor acht am Abend": "time Viertel vor acht am Abend = 19:45",
		"7 Uhr früh":                "time 7 Uhr früh = 07:00",
		"um 0:15":                   "time um 0:15 = 00:15",
		"24:00":                     "time 24:00 = 00:00",
		"25:00 und 12:60 und 12.30": "",
		"12.30 Uhr":                 "time 12.30 Uhr = 12:30",
		"um 10 Euro, um 3 Tage":     "",
		"um 7,5":                    "",
		"um 100":                    "",
		"Seite 7":                   "",
		"halb so groß, ein Viertel": "",
		"halb null":                 "",
		"Viertel nach":              "",
		"Treffen um\nsieben":        "",
		"um 1:30:45":                "",
		"um 12:30 nachmittags":      "time um 12:30 nachmittags = 12:30",
		"um 1:30 nachmittags":       "time um 1:30 nachmittags = 13:30",
		"Mitternacht":               "time Mitternacht = 00:00",
		"zehn vor zwölf Uhr":        "time zehn vor zwölf = 11:50 23:50",
		"zwanzig nach 21":           "time zwanzig nach 21 = 21:20",
	})
	checkExtract(t, newExt(t, ExtractorOptions{Language: English(), Kinds: []Kind{KindTime}}), map[string]string{
		"7:30":                    "time 7:30 = 07:30 19:30",
		"19:30":                   "time 19:30 = 19:30",
		"7 pm and 7am":            "time 7 pm = 19:00 | time 7am = 07:00",
		"12 am, 12 pm":            "time 12 am = 00:00 | time 12 pm = 12:00",
		"seven o'clock":           "time seven o'clock = 07:00 19:00",
		"half seven":              "time half seven = 07:30 19:30",
		"ten to eight":            "time ten to eight = 07:50 19:50",
		"a quarter past six":      "time a quarter past six = 06:15 18:15",
		"at 7 in the evening":     "time at 7 in the evening = 19:00",
		"at eleven at night":      "time at eleven at night = 23:00",
		"at 5 percent":            "",
		"at midnight and at noon": "time at midnight = 00:00 | time at noon = 12:00",
	})
}

func TestExtractDate(t *testing.T) {
	// corpusRef is Friday, 27 November 2026.
	checkExtract(t, newExt(t, ExtractorOptions{Kinds: []Kind{KindDate}}), map[string]string{
		"3.4.26 und 03.04.2026":          "date 3.4.26 = 2026-04-03 | date 03.04.2026 = 2026-04-03",
		"3.4. und 3.4":                   "date 3.4. = 2026-04-03",
		"am 1. Jan. 2027, 1. Mrz":        "date am 1. Jan. 2027 = 2027-01-01 | date 1. Mrz = 2026-03-01",
		"am 29. Februar 2028":            "date am 29. Februar 2028 = 2028-02-29",
		"am 29. Februar 2027":            "",
		"am 3. Juni, 2026":               "date am 3. Juni, 2026 = 2026-06-03",
		"am 3. Juni, 2026-04-03":         "date am 3. Juni = 2026-06-03 | date 2026-04-03 = 2026-04-03",
		"Jan kommt am Freitag":           "date am Freitag = 2026-12-04",
		"diesen Freitag, diesen Samstag": "date diesen Freitag = 2026-11-27 | date diesen Samstag = 2026-11-28",
		"letzten Freitag":                "date letzten Freitag = 2026-11-20",
		"vorgestern und heute":           "date vorgestern = 2026-11-25 | date heute = 2026-11-27",
		"am Morgen, jeden Morgen":        "",
		"in einem Monat, in 2 Jahren":    "date in einem Monat = 2026-12-27 | date in 2 Jahren = 2028-11-27",
		"vor 3 Wochen":                   "date vor 3 Wochen = 2026-11-06",
		"3 Tage später":                  "",
		"in drei":                        "",
		"2026-13-01, 2026-1-5":           "date 2026-1-5 = 2026-01-05",
		"1.2.3.4":                        "",
		"Kapitel 3.4. Seite 5":           "date 3.4. = 2026-04-03",
		"am\nFreitag":                    "date Freitag = 2026-12-04",
		"nächsten\nFreitag":              "date Freitag = 2026-12-04",
		"am 3.":                          "",
		"Freitags gehe ich schwimmen":    "",
		"Am Sonnabend":                   "date Am Sonnabend = 2026-11-28",
		"am 31.12.2026 um 23:59":         "date am 31.12.2026 = 2026-12-31",
		"vom 3.4.2026bis":                "",
	})
	en := newExt(t, ExtractorOptions{Language: English(), Kinds: []Kind{KindDate}})
	checkExtract(t, en, map[string]string{
		"4/3/2026 and 4/3":               "date 4/3/2026 = 2026-04-03",
		"3 April 2026, the 3rd of April": "date 3 April 2026 = 2026-04-03 | date 3rd of April = 2026-04-03",
		"Dec. 24":                        "date Dec. 24 = 2026-12-24",
		"May I come?":                    "",
		"the day after tomorrow":         "date the day after tomorrow = 2026-11-29",
		"last Monday, this Friday":       "date last Monday = 2026-11-23 | date this Friday = 2026-11-27",
		"a week ago, in a year":          "date a week ago = 2026-11-20 | date in a year = 2027-11-27",
		"2 days":                         "",
		"April":                          "",
	})
	uk := English()
	uk.DateOrder = "DMY"
	checkExtract(t, newExt(t, ExtractorOptions{Language: uk, Kinds: []Kind{KindDate}}), map[string]string{
		"4/3/2026": "date 4/3/2026 = 2026-03-04",
	})
	// Without a reference date, relative dates and dates without a year
	// are skipped.
	e := newExt(t, ExtractorOptions{Kinds: []Kind{KindDate}})
	if got := show(e.Extract("morgen, am 3.4., am 3.4.2026, nächsten Freitag", time.Time{})); got != "date am 3.4.2026 = 2026-04-03" {
		t.Errorf("zero ref: %s", got)
	}
	// Dates are in the location of the reference.
	loc := time.FixedZone("X", 5*3600)
	vs := e.Extract("morgen", time.Date(2026, 11, 27, 23, 30, 0, 0, loc))
	if len(vs) != 1 || vs[0].Date.Location() != loc || vs[0].Date.Day() != 28 || vs[0].Date.Hour() != 0 {
		t.Errorf("location: %+v", vs)
	}
}

// MAT-021: custom patterns win ties and can reject matches.
func TestCustomPatterns(t *testing.T) {
	room := Pattern{Kind: "room", Regexp: regexp.MustCompile(`Zimmer (\d+)`), Convert: func(g []string) (any, bool) {
		n, err := strconv.Atoi(g[1])
		return n, err == nil && n < 500
	}}
	code := Pattern{Kind: "code", Regexp: regexp.MustCompile(`[A-Z]{2}-\d{3}|x*`)}
	e := newExt(t, ExtractorOptions{Patterns: []Pattern{room, code}})
	checkExtract(t, e, map[string]string{
		"Zimmer 12 und Zimmer 512 um 7 Uhr, Code AB-123": "room Zimmer 12 = 12 | number 512 = 512 | time um 7 Uhr = 07:00 | code AB-123 = AB-123",
	})
	only := newExt(t, ExtractorOptions{Patterns: []Pattern{room}, Kinds: []Kind{"room"}})
	checkExtract(t, only, map[string]string{"Zimmer 12 um 7 Uhr": "room Zimmer 12 = 12"})
	none := newExt(t, ExtractorOptions{Patterns: []Pattern{room}, Kinds: []Kind{KindTime}})
	checkExtract(t, none, map[string]string{"Zimmer 12 um 7 Uhr": "time um 7 Uhr = 07:00"})
}

func TestExtractorOptionsInvalid(t *testing.T) {
	for name, opts := range map[string]ExtractorOptions{
		"pattern kind":    {Patterns: []Pattern{{Regexp: regexp.MustCompile("x")}}},
		"pattern regexp":  {Patterns: []Pattern{{Kind: "x"}}},
		"builtin kind":    {Patterns: []Pattern{{Kind: KindTime, Regexp: regexp.MustCompile("x")}}},
		"phone digits":    {Phone: &PhoneFormat{MinDigits: 9, MaxDigits: 8}},
		"date order":      {Language: &Language{DateOrder: "YDM"}},
		"separator":       {Language: &Language{DecimalSeparator: ",,"}},
		"currency code":   {Language: &Language{Currencies: []Currency{{Words: []string{"x"}}}}},
		"phone too short": {Phone: &PhoneFormat{MinDigits: 20}},
	} {
		if _, err := NewExtractor(opts); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// An empty language recognizes only digits.
	e := newExt(t, ExtractorOptions{Language: &Language{}})
	checkExtract(t, e, map[string]string{"zwölf 12": "number 12 = 12"})
}

// Overlapping values: the longest wins.
func TestExtractOverlaps(t *testing.T) {
	e := newExt(t, ExtractorOptions{})
	checkExtract(t, e, map[string]string{
		"am 24.12. um 18 Uhr kostet es 12,50 €": "date am 24.12. = 2026-12-24 | time um 18 Uhr = 18:00 | money 12,50 € = 1250 EUR",
		"":                             "",
		"Über 3 Brücken musst du gehn": "number 3 = 3",
	})
	vs := e.Extract("Grüße: um halb acht für 3,50 €", corpusRef)
	for _, v := range vs {
		if v.Text != "Grüße: um halb acht für 3,50 €"[v.Start:v.End] {
			t.Errorf("bad offsets %+v", v)
		}
		if v.RuneStart != utf8.RuneCountInString("Grüße: um halb acht für 3,50 €"[:v.Start]) {
			t.Errorf("bad rune offset %+v", v)
		}
	}
	if len(vs) != 2 || !vs[0].Ambiguous() || vs[1].Ambiguous() {
		t.Errorf("values %+v", vs)
	}
}

func FuzzExtract(f *testing.F) {
	de := newExt(f, ExtractorOptions{})
	en := newExt(f, ExtractorOptions{Language: English()})
	for _, l := range loadCorpus(f) {
		f.Add(l.Text)
	}
	f.Add("+49 (0)30 12-34/56 um halb 8 am 3.4. 1.234,-- €\xff")
	f.Fuzz(func(t *testing.T, text string) {
		for _, e := range []*Extractor{de, en} {
			end := 0
			for _, v := range e.Extract(text, corpusRef) {
				if v.Start < end || v.End <= v.Start || v.End > len(text) || text[v.Start:v.End] != v.Text {
					t.Fatalf("bad value %+v in %q", v, text)
				}
				if v.Kind == KindTime && (len(v.Minutes) == 0 || v.Minutes[0] < 0 || v.Minutes[len(v.Minutes)-1] >= 1440) {
					t.Fatalf("bad time %+v", v)
				}
				end = v.End
			}
		}
	})
}

// MAT-030: the package needs no model; it imports nothing from the module
// but the Unicode tables.
func TestNoModelDependency(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		f, err := parser.ParseFile(fset, name, src, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		for _, imp := range f.Imports {
			path, _ := strconv.Unquote(imp.Path.Value)
			if strings.HasPrefix(path, "github.com/breskos/gopher-embed") && path != "github.com/breskos/gopher-embed/internal/unicodedata" {
				t.Errorf("%s imports %s", name, path)
			}
		}
	}
}

func TestLanguageCopies(t *testing.T) {
	a, b := German(), German()
	a.Suffixes[0] = "x"
	if b.Suffixes[0] == "x" || !reflect.DeepEqual(German().Suffixes, b.Suffixes) {
		t.Error("German() shares its tables")
	}
}
