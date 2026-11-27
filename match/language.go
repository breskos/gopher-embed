package match

import (
	"fmt"
	"strings"
)

// Language holds the rules of one language as a table (OFE-08): inflection
// of names, number words, currencies, and the words of times and dates.
// German and English are built in; other languages are new tables.
//
// Words are written naturally ("nächsten", "März"); they are folded like the
// text (lower case, ä → ae, ß → ss), so "naechsten" matches too. Phrases may
// have several words ("in the morning").
//
// Get a copy with German or English and change fields to adapt it, for
// example the currencies of a game world.
type Language struct {
	Name string

	// Suffixes are inflection endings a name may carry in the text, such
	// as the genitive s ("Leas") (MAT-005). A suffix that is only an
	// apostrophe applies after s, x and z ("Jonas'").
	Suffixes []string
	// DeclensionSuffixes are endings of the last word of declined names
	// ("zum Goldenen Hirschen"), see GazetteerOptions.Declined.
	DeclensionSuffixes []string
	// AdjectiveEndings are swapped for each other in the other words of
	// declined names ("Goldener" → "Goldenen").
	AdjectiveEndings []string

	// DecimalSeparator and GroupSeparator are used in numbers written with
	// digits ("1.234,5" in German).
	DecimalSeparator, GroupSeparator string
	// ParseNumber reads a number written in words from the start of words
	// (folded tokens; punctuation such as "-" is its own token). It returns
	// the value and how many tokens it used, 0 if there is no number.
	ParseNumber func(words []string) (value int64, used int)
	// One are words that count as 1 inside phrases ("in einer Woche",
	// "a week ago"), but are not numbers on their own.
	One []string

	// And joins a minor amount to an amount ("12 Euro und 50 Cent").
	And []string

	// Currencies are the currencies amounts are recognized in; the first
	// one that has a minor word ("Cent") is used for minor amounts alone.
	Currencies []Currency

	// Clock24 is true if times written with digits use the 24-hour clock
	// ("7:30" is morning only). Otherwise they have two readings unless
	// AM or PM follows.
	Clock24 bool
	// At precedes a time ("um sieben").
	At []string
	// OClock follows the hour ("sieben Uhr").
	OClock []string
	// Past and To relate minutes to an hour ("zehn nach sieben").
	Past, To []string
	// Quarter, Half and ThreeQuarters are fractions of an hour.
	Quarter, Half, ThreeQuarters []string
	// HalfBefore is true if "half H" means H-1:30 (German "halb acht").
	// "Half past H" always uses Past.
	HalfBefore bool
	// Measures are words after a number that make it a measure rather
	// than a time ("um 10 Prozent"); currencies and the date units count
	// too.
	Measures []string
	// MinuteWords may follow minutes ("zehn Minuten nach sieben").
	MinuteWords []string
	// Noon and Midnight are times on their own.
	Noon, Midnight []string
	// AM, PM and Night follow a time and decide between its readings
	// ("um sieben abends"). Night is the evening for hours from 6 on and
	// the early morning before.
	AM, PM, Night []string

	// Months lists the names and abbreviations of each month, January
	// first, the full name first; forms of up to 4 letters after it are
	// abbreviations and may take a dot.
	Months [12][]string
	// Weekdays lists the names of each day, Sunday first as in
	// time.Weekday. Weekdays stand alone ("am Freitag"), so avoid
	// abbreviations that are also words ("So", "Do").
	Weekdays [7][]string
	// DateOrder is the order of numeric dates: "DMY" ("3.4.2026") or "MDY"
	// ("4/3/2026"), with DateSeparator between the parts. Year-month-day
	// with "-" (ISO 8601) is always recognized.
	DateOrder, DateSeparator string
	// OrdinalSuffixes follow day numbers ("3rd"); German writes "3.".
	OrdinalSuffixes []string
	// OrdinalDot is true if a day number takes a dot ("3. April").
	OrdinalDot bool
	// RelativeDays are days relative to the reference date ("morgen": 1).
	RelativeDays map[string]int
	// NotAfter lists, for words of RelativeDays, words after which they
	// mean something else ("am Morgen", "guten Morgen").
	NotAfter map[string][]string
	// On may precede a date ("am Freitag").
	On []string
	// Next, This and Last qualify weekdays ("nächsten Freitag").
	Next, This, Last []string
	// In and Ago make dates relative to the reference date: "in drei
	// Tagen", "vor drei Tagen" (AgoFirst) or "three days ago".
	In, Ago  []string
	AgoFirst bool
	// Day, Week, Month and Year are the units of relative dates, with all
	// inflected forms.
	Day, Week, Month, Year []string
}

// Currency describes one currency for amounts (MAT-020).
type Currency struct {
	// Code is reported in Value.Currency, such as "EUR".
	Code string
	// Symbols stand before or after the amount ("€"); Words follow it
	// ("Euro", "EUR").
	Symbols, Words []string
	// MinorWords name the minor unit ("Cent").
	MinorWords []string
	// Minor is the number of minor units per unit; 0 means 100.
	Minor int64
}

// German returns the rules for German.
func German() *Language {
	return &Language{
		Name:               "de",
		Suffixes:           []string{"s", "'s", "'"},
		DeclensionSuffixes: []string{"s", "es", "n", "en"},
		AdjectiveEndings:   []string{"e", "en", "em", "er", "es"},
		DecimalSeparator:   ",",
		GroupSeparator:     ".",
		ParseNumber:        parseGermanNumber,
		One:                []string{"ein", "eine", "einen", "einem", "einer", "eines"},
		And:                []string{"und"},
		Currencies: []Currency{
			{Code: "EUR", Symbols: []string{"€"}, Words: []string{"Euro", "EUR", "Eur"}, MinorWords: []string{"Cent", "ct"}},
			{Code: "USD", Symbols: []string{"$"}, Words: []string{"Dollar", "USD"}, MinorWords: []string{"Cent"}},
			{Code: "GBP", Symbols: []string{"£"}, Words: []string{"Pfund", "GBP"}, MinorWords: []string{"Pence", "Penny"}},
			{Code: "CHF", Words: []string{"Franken", "CHF", "Fr"}, MinorWords: []string{"Rappen", "Rp"}},
		},
		Clock24:       true,
		At:            []string{"um", "gegen", "ab", "bis"},
		OClock:        []string{"Uhr"},
		Past:          []string{"nach"},
		To:            []string{"vor"},
		Quarter:       []string{"viertel"},
		Half:          []string{"halb"},
		ThreeQuarters: []string{"dreiviertel"},
		HalfBefore:    true,
		MinuteWords:   []string{"Minuten", "Minute"},
		Measures: []string{"Prozent", "Prozentpunkte", "Grad", "Mal", "Stück", "Meter", "Kilometer",
			"Zentimeter", "Kilo", "Kilogramm", "Gramm", "Liter", "Stunden", "Minuten", "Sekunden", "Personen",
			"Leute", "km", "m", "cm", "kg", "g", "l"},
		Midnight: []string{"Mitternacht"},
		AM:       []string{"morgens", "früh", "vormittags", "am Morgen", "am Vormittag", "in der Früh"},
		PM:       []string{"nachmittags", "abends", "am Nachmittag", "am Abend"},
		Night:    []string{"nachts", "in der Nacht"},
		Months: [12][]string{
			{"Januar", "Jänner", "Jan"}, {"Februar", "Feber", "Feb"}, {"März", "Mär", "Mrz"},
			{"April", "Apr"}, {"Mai"}, {"Juni", "Jun"}, {"Juli", "Jul"}, {"August", "Aug"},
			{"September", "Sep", "Sept"}, {"Oktober", "Okt"}, {"November", "Nov"}, {"Dezember", "Dez"},
		},
		Weekdays: [7][]string{
			{"Sonntag"}, {"Montag"}, {"Dienstag"}, {"Mittwoch"},
			{"Donnerstag"}, {"Freitag"}, {"Samstag", "Sonnabend"},
		},
		DateOrder:     "DMY",
		DateSeparator: ".",
		OrdinalDot:    true,
		RelativeDays: map[string]int{
			"heute": 0, "morgen": 1, "übermorgen": 2, "gestern": -1, "vorgestern": -2,
		},
		NotAfter: map[string][]string{
			"morgen": {"am", "heute", "gestern", "guten", "jeden", "den", "der", "dem", "diesen", "einen", "am frühen"},
		},
		On:       []string{"am"},
		Next:     []string{"nächsten", "nächster", "nächste", "kommenden", "kommender", "kommende"},
		This:     []string{"diesen", "dieser", "diese"},
		Last:     []string{"letzten", "letzter", "letzte", "vergangenen", "vergangener", "vergangene", "vorigen", "voriger", "vorige"},
		In:       []string{"in"},
		Ago:      []string{"vor"},
		AgoFirst: true,
		Day:      []string{"Tag", "Tage", "Tagen"},
		Week:     []string{"Woche", "Wochen"},
		Month:    []string{"Monat", "Monate", "Monaten"},
		Year:     []string{"Jahr", "Jahre", "Jahren"},
	}
}

// English returns the rules for English. Numeric dates are read as
// month/day/year (US); set DateOrder to "DMY" for British texts.
func English() *Language {
	return &Language{
		Name:             "en",
		Suffixes:         []string{"'s", "'"},
		DecimalSeparator: ".",
		GroupSeparator:   ",",
		ParseNumber:      parseEnglishNumber,
		One:              []string{"a", "an", "one"},
		And:              []string{"and"},
		Currencies: []Currency{
			{Code: "USD", Symbols: []string{"$"}, Words: []string{"dollar", "dollars", "USD"}, MinorWords: []string{"cent", "cents"}},
			{Code: "EUR", Symbols: []string{"€"}, Words: []string{"euro", "euros", "EUR"}, MinorWords: []string{"cent", "cents"}},
			{Code: "GBP", Symbols: []string{"£"}, Words: []string{"pound", "pounds", "GBP"}, MinorWords: []string{"penny", "pence", "p"}},
		},
		At:          []string{"at", "around", "by", "until"},
		OClock:      []string{"o'clock", "oclock"},
		Past:        []string{"past", "after"},
		To:          []string{"to", "before"},
		Quarter:     []string{"quarter", "a quarter"},
		Half:        []string{"half"},
		MinuteWords: []string{"minutes", "minute"},
		Measures: []string{"percent", "per cent", "degrees", "times", "meters", "metres", "miles", "kilometers",
			"pounds", "kilos", "hours", "minutes", "seconds", "people", "km", "m", "cm", "kg", "lb", "lbs"},
		Noon:     []string{"noon", "midday"},
		Midnight: []string{"midnight"},
		AM:       []string{"am", "a.m.", "in the morning"},
		PM:       []string{"pm", "p.m.", "in the afternoon", "in the evening"},
		Night:    []string{"at night"},
		Months: [12][]string{
			{"January", "Jan"}, {"February", "Feb"}, {"March", "Mar"}, {"April", "Apr"}, {"May"},
			{"June", "Jun"}, {"July", "Jul"}, {"August", "Aug"}, {"September", "Sep", "Sept"},
			{"October", "Oct"}, {"November", "Nov"}, {"December", "Dec"},
		},
		Weekdays: [7][]string{
			{"Sunday"}, {"Monday"}, {"Tuesday"}, {"Wednesday"},
			{"Thursday"}, {"Friday"}, {"Saturday"},
		},
		DateOrder:       "MDY",
		DateSeparator:   "/",
		OrdinalSuffixes: []string{"st", "nd", "rd", "th"},
		RelativeDays: map[string]int{
			"today": 0, "tomorrow": 1, "yesterday": -1,
			"the day after tomorrow": 2, "the day before yesterday": -2,
		},
		On:    []string{"on"},
		Next:  []string{"next", "coming"},
		This:  []string{"this"},
		Last:  []string{"last", "past", "previous"},
		In:    []string{"in"},
		Ago:   []string{"ago"},
		Day:   []string{"day", "days"},
		Week:  []string{"week", "weeks"},
		Month: []string{"month", "months"},
		Year:  []string{"year", "years"},
	}
}

// lang is a Language prepared for matching: everything folded and split
// into tokens.
type lang struct {
	suffixes, declSuffixes, adjEndings []string

	decimal, group string
	parseNumber    func([]string) (int64, int)
	one            map[string]bool
	and            phrases

	currencies []Currency
	// curSymbol, curWord and curMinor name currencies by index.
	curSymbol, curWord, curMinor []phraseRef

	clock24                    bool
	at, oclock, past, to       phrases
	quarter, half, threeQuart  phrases
	minuteWords                phrases
	measures                   phrases
	noon, midnight, am, pm, nt phrases
	halfBefore                 bool

	months     map[string]int
	monthAbbr  map[string]bool
	weekdays   map[string]int
	dateOrder  string
	dateSep    string
	ordinals   map[string]bool
	ordinalDot bool
	relDays    []relDay
	on         phrases
	next, this phrases
	last       phrases
	in, ago    phrases
	agoFirst   bool
	units      [4]phrases // day, week, month, year
}

type phraseRef struct {
	words []string
	index int
}

type relDay struct {
	words    []string
	offset   int
	notAfter phrases
}

// phrases is a set of token sequences.
type phrases [][]string

func makePhrases(ss []string) phrases {
	var p phrases
	for _, s := range ss {
		if w := phraseTokens(s); len(w) > 0 {
			p = append(p, w)
		}
	}
	return p
}

// match returns the number of tokens of the longest phrase that starts at
// toks[i], or 0.
func (p phrases) match(toks []tok, i int) int {
	best := 0
	for _, ph := range p {
		if len(ph) <= best || i+len(ph) > len(toks) {
			continue
		}
		ok := true
		for k, w := range ph {
			if toks[i+k].s != w || (k > 0 && toks[i+k].nl) {
				ok = false
				break
			}
		}
		if ok {
			best = len(ph)
		}
	}
	return best
}

func foldWords(ss []string) []string {
	var out []string
	for _, s := range ss {
		if f, ok := foldString(s, foldText); ok {
			out = append(out, f)
		}
	}
	return out
}

func wordSet(ss []string) map[string]bool {
	m := make(map[string]bool)
	for _, s := range foldWords(ss) {
		m[s] = true
	}
	return m
}

func compileLanguage(l *Language) (*lang, error) {
	if l == nil {
		l = German()
	}
	c := &lang{
		suffixes:     foldWords(l.Suffixes),
		declSuffixes: foldWords(l.DeclensionSuffixes),
		adjEndings:   foldWords(l.AdjectiveEndings),
		decimal:      l.DecimalSeparator,
		group:        l.GroupSeparator,
		parseNumber:  l.ParseNumber,
		one:          wordSet(l.One),
		and:          makePhrases(l.And),
		currencies:   append([]Currency(nil), l.Currencies...),
		clock24:      l.Clock24,
		at:           makePhrases(l.At),
		oclock:       makePhrases(l.OClock),
		past:         makePhrases(l.Past),
		to:           makePhrases(l.To),
		quarter:      makePhrases(l.Quarter),
		half:         makePhrases(l.Half),
		threeQuart:   makePhrases(l.ThreeQuarters),
		minuteWords:  makePhrases(l.MinuteWords),
		measures:     makePhrases(l.Measures),
		noon:         makePhrases(l.Noon),
		midnight:     makePhrases(l.Midnight),
		am:           makePhrases(l.AM),
		pm:           makePhrases(l.PM),
		nt:           makePhrases(l.Night),
		halfBefore:   l.HalfBefore,
		months:       map[string]int{},
		monthAbbr:    map[string]bool{},
		weekdays:     map[string]int{},
		dateOrder:    l.DateOrder,
		dateSep:      l.DateSeparator,
		ordinals:     wordSet(l.OrdinalSuffixes),
		ordinalDot:   l.OrdinalDot,
		on:           makePhrases(l.On),
		next:         makePhrases(l.Next),
		this:         makePhrases(l.This),
		last:         makePhrases(l.Last),
		in:           makePhrases(l.In),
		ago:          makePhrases(l.Ago),
		agoFirst:     l.AgoFirst,
		units:        [4]phrases{makePhrases(l.Day), makePhrases(l.Week), makePhrases(l.Month), makePhrases(l.Year)},
	}
	if c.parseNumber == nil {
		c.parseNumber = func([]string) (int64, int) { return 0, 0 }
	}
	switch l.DateOrder {
	case "", "DMY", "MDY":
	default:
		return nil, fmt.Errorf("%w: date order %q", ErrInvalid, l.DateOrder)
	}
	if len([]rune(l.DecimalSeparator)) > 1 || len([]rune(l.GroupSeparator)) > 1 || len([]rune(l.DateSeparator)) > 1 {
		return nil, fmt.Errorf("%w: separators must be one character", ErrInvalid)
	}
	for i, cur := range c.currencies {
		if cur.Code == "" {
			return nil, fmt.Errorf("%w: currency without code", ErrInvalid)
		}
		if cur.Minor == 0 {
			c.currencies[i].Minor = 100
		}
		add := func(dst *[]phraseRef, ss []string) {
			for _, w := range makePhrases(ss) {
				*dst = append(*dst, phraseRef{w, i})
			}
		}
		add(&c.curSymbol, cur.Symbols)
		add(&c.curWord, cur.Words)
		add(&c.curMinor, cur.MinorWords)
	}
	for m, names := range l.Months {
		for k, w := range foldWords(names) {
			c.months[w] = m + 1
			// Short forms after the first name are abbreviations, which
			// may take a dot ("Apr.").
			if k > 0 && len([]rune(w)) <= 4 {
				c.monthAbbr[w] = true
			}
		}
	}
	for d, names := range l.Weekdays {
		for _, w := range foldWords(names) {
			c.weekdays[w] = d
		}
	}
	for phrase, off := range l.RelativeDays {
		w := phraseTokens(phrase)
		if len(w) == 0 {
			continue
		}
		c.relDays = append(c.relDays, relDay{words: w, offset: off, notAfter: makePhrases(l.NotAfter[phrase])})
	}
	// Longest phrases first, then alphabetical, so that matching does not
	// depend on map order.
	sortRelDays(c.relDays)
	return c, nil
}

func sortRelDays(r []relDay) {
	for i := 1; i < len(r); i++ {
		for j := i; j > 0 && relLess(r[j], r[j-1]); j-- {
			r[j], r[j-1] = r[j-1], r[j]
		}
	}
}

func relLess(a, b relDay) bool {
	if len(a.words) != len(b.words) {
		return len(a.words) > len(b.words)
	}
	return strings.Join(a.words, " ") < strings.Join(b.words, " ")
}

// German number words, folded.
var (
	deUnits = map[string]int64{"ein": 1, "eins": 1, "zwei": 2, "zwo": 2, "drei": 3, "vier": 4,
		"fuenf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9}
	deTeens = map[string]int64{"zehn": 10, "elf": 11, "zwoelf": 12, "dreizehn": 13, "vierzehn": 14,
		"fuenfzehn": 15, "sechzehn": 16, "siebzehn": 17, "achtzehn": 18, "neunzehn": 19}
	deTens = map[string]int64{"zwanzig": 20, "dreissig": 30, "vierzig": 40, "fuenfzig": 50,
		"sechzig": 60, "siebzig": 70, "achtzig": 80, "neunzig": 90}
)

// parseGermanNumber reads one German number word up to 999999, written as
// one word as German does ("zweihundertdreiundvierzig"). "ein" alone is an
// article, not a number.
func parseGermanNumber(words []string) (int64, int) {
	if len(words) == 0 {
		return 0, 0
	}
	w := words[0]
	if w == "null" {
		return 0, 1
	}
	if w == "ein" {
		return 0, 0
	}
	if v, ok := deBelowMillion(w); ok {
		return v, 1
	}
	return 0, 0
}

func deBelowMillion(s string) (int64, bool) {
	if i := strings.Index(s, "tausend"); i >= 0 {
		var k int64 = 1
		if pre := s[:i]; pre != "" && pre != "ein" {
			v, ok := deBelowThousand(pre)
			if !ok || pre == "eins" {
				return 0, false
			}
			k = v
		}
		rest := strings.TrimPrefix(s[i+len("tausend"):], "und")
		if rest == "" {
			return k * 1000, true
		}
		v, ok := deBelowThousand(rest)
		return k*1000 + v, ok
	}
	return deBelowThousand(s)
}

func deBelowThousand(s string) (int64, bool) {
	if i := strings.Index(s, "hundert"); i >= 0 {
		var h int64 = 1
		if pre := s[:i]; pre != "" && pre != "ein" {
			v, ok := deUnits[pre]
			if !ok || pre == "eins" {
				return 0, false
			}
			h = v
		}
		rest := strings.TrimPrefix(s[i+len("hundert"):], "und")
		if rest == "" {
			return h * 100, true
		}
		v, ok := deBelowHundred(rest)
		return h*100 + v, ok
	}
	return deBelowHundred(s)
}

func deBelowHundred(s string) (int64, bool) {
	if v, ok := deUnits[s]; ok && s != "ein" {
		return v, true
	}
	if v, ok := deTeens[s]; ok {
		return v, true
	}
	if v, ok := deTens[s]; ok {
		return v, true
	}
	if i := strings.Index(s, "und"); i > 0 {
		u, ok1 := deUnits[s[:i]]
		t, ok2 := deTens[s[i+3:]]
		if ok1 && ok2 && s[:i] != "eins" {
			return u + t, true
		}
	}
	return 0, false
}

// English number words.
var (
	enUnits = map[string]int64{"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
		"seven": 7, "eight": 8, "nine": 9}
	enTeens = map[string]int64{"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
		"fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
	enTens = map[string]int64{"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
		"seventy": 70, "eighty": 80, "ninety": 90}
)

// parseEnglishNumber reads English number words up to 999999: "twenty-two",
// "one hundred and five", "three thousand two hundred".
func parseEnglishNumber(w []string) (int64, int) {
	if len(w) > 0 && w[0] == "zero" {
		return 0, 1
	}
	v, n := enGroup(w)
	if n == 0 {
		return 0, 0
	}
	if n < len(w) && w[n] == "thousand" {
		v *= 1000
		n++
		k := n
		if k < len(w) && w[k] == "and" {
			k++
		}
		if r, m := enGroup(w[k:]); m > 0 {
			v += r
			n = k + m
		}
	}
	return v, n
}

// enGroup reads a number below 1000.
func enGroup(w []string) (int64, int) {
	v, n := enSmall(w)
	if n == 0 {
		return 0, 0
	}
	if n < len(w) && w[n] == "hundred" && v < 10 {
		v *= 100
		n++
		k := n
		if k < len(w) && w[k] == "and" {
			k++
		}
		if r, m := enSmall(w[k:]); m > 0 {
			v += r
			n = k + m
		}
	}
	return v, n
}

// enSmall reads a number below 100.
func enSmall(w []string) (int64, int) {
	if len(w) == 0 {
		return 0, 0
	}
	if v, ok := enUnits[w[0]]; ok {
		return v, 1
	}
	if v, ok := enTeens[w[0]]; ok {
		return v, 1
	}
	t, ok := enTens[w[0]]
	if !ok {
		return 0, 0
	}
	if len(w) >= 3 && w[1] == "-" {
		if u, ok := enUnits[w[2]]; ok {
			return t + u, 3
		}
	}
	if len(w) >= 2 {
		if u, ok := enUnits[w[1]]; ok {
			return t + u, 2
		}
	}
	return t, 1
}
