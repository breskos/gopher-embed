package match

import (
	"fmt"
	"regexp"
	"sort"
	"sync"
	"time"
)

// Kind names what a Value is.
type Kind string

// The built-in kinds (MAT-020). Custom patterns choose their own.
const (
	KindPhone  Kind = "phone"
	KindMoney  Kind = "money"
	KindDate   Kind = "date"
	KindTime   Kind = "time"
	KindNumber Kind = "number"
)

// builtinKinds in the order they win ties between overlapping values of
// the same length.
var builtinKinds = []Kind{KindPhone, KindMoney, KindDate, KindTime, KindNumber}

// Value is a phone number, amount, time, date, number or custom pattern
// found in a text, with its normalized value.
type Value struct {
	Kind Kind
	// Start and End are byte offsets, RuneStart and RuneEnd rune offsets
	// into the text; Text is text[Start:End].
	Start, End         int
	RuneStart, RuneEnd int
	Text               string

	// Number is the value of a number, and the amount of money in units
	// (12.5 for "12,50 €").
	Number float64
	// Cents is an amount in minor units (1250), Currency its code ("EUR").
	Cents    int64
	Currency string
	// Minutes are the readings of a time in minutes since midnight,
	// ascending. "um sieben" has two (420 and 1140, MAT-022), "19:30" one.
	Minutes []int
	// Date is a date at midnight in the location of the reference time.
	Date time.Time
	// Phone is a phone number with only digits and a leading +, such as
	// "+49301234567".
	Phone string
	// Custom is what the Convert function of a custom pattern returned.
	Custom any
}

// Ambiguous reports whether a time has more than one reading.
func (v Value) Ambiguous() bool { return len(v.Minutes) > 1 }

// Pattern is a custom pattern (MAT-021).
type Pattern struct {
	Kind   Kind
	Regexp *regexp.Regexp
	// Convert turns the submatches (0 is the whole match) into the value
	// stored in Value.Custom; false rejects the match. nil stores the
	// matched text.
	Convert func(groups []string) (any, bool)
}

// PhoneFormat describes the phone numbers to recognize (MAT-020).
//
// The built-in recognizer accepts numbers that start with + or with the
// trunk prefix, in groups separated by single spaces, "/" or "-", with the
// area code in parentheses or "(0)" after the country code: "030 1234567",
// "(030) 123 45 67", "+49 (0)30 1234567", "0171-1234567".
type PhoneFormat struct {
	// CountryCode is put in front of national numbers ("49"); empty keeps
	// them as written.
	CountryCode string
	// TrunkPrefix starts national numbers ("0").
	TrunkPrefix string
	// MinDigits and MaxDigits bound the number of digits; 0 means 6 and
	// 15.
	MinDigits, MaxDigits int
	// Pattern, if set, replaces the built-in recognizer, for the formats
	// of a game world ("42-1337"). Value.Phone keeps the digits and a
	// leading + of the match.
	Pattern *regexp.Regexp
}

// GermanPhone is the default phone format.
func GermanPhone() PhoneFormat {
	return PhoneFormat{CountryCode: "49", TrunkPrefix: "0", MinDigits: 6, MaxDigits: 15}
}

// ExtractorOptions configure an Extractor. The zero value is usable.
type ExtractorOptions struct {
	// Language gives the words; nil means German.
	Language *Language
	// Kinds limits the result to these kinds; nil means all.
	Kinds []Kind
	// Phone is the phone number format; nil means GermanPhone.
	Phone *PhoneFormat
	// Patterns are custom patterns; on overlaps of the same length they
	// win over the built-in kinds, earlier ones over later ones.
	Patterns []Pattern
}

// Extractor finds phone numbers, amounts, times, dates and numbers in
// texts (MAT-020 ff.). It is immutable and safe for concurrent use.
type Extractor struct {
	lang     *lang
	kinds    map[Kind]bool
	phone    PhoneFormat
	patterns []Pattern
}

// NewExtractor returns an extractor.
func NewExtractor(opts ExtractorOptions) (*Extractor, error) {
	l, err := compileLanguage(opts.Language)
	if err != nil {
		return nil, err
	}
	e := &Extractor{lang: l, phone: GermanPhone()}
	if opts.Phone != nil {
		e.phone = *opts.Phone
	}
	if e.phone.MinDigits == 0 {
		e.phone.MinDigits = 6
	}
	if e.phone.MaxDigits == 0 {
		e.phone.MaxDigits = 15
	}
	if e.phone.MinDigits > e.phone.MaxDigits {
		return nil, fmt.Errorf("%w: phone digits %d > %d", ErrInvalid, e.phone.MinDigits, e.phone.MaxDigits)
	}
	for _, p := range opts.Patterns {
		if p.Kind == "" || p.Regexp == nil {
			return nil, fmt.Errorf("%w: pattern needs a kind and a regular expression", ErrInvalid)
		}
		for _, k := range builtinKinds {
			if p.Kind == k {
				return nil, fmt.Errorf("%w: pattern kind %q is built in", ErrInvalid, k)
			}
		}
	}
	e.patterns = append(e.patterns, opts.Patterns...)
	if opts.Kinds != nil {
		e.kinds = map[Kind]bool{}
		for _, k := range opts.Kinds {
			e.kinds[k] = true
		}
	}
	return e, nil
}

func (e *Extractor) wants(k Kind) bool { return e.kinds == nil || e.kinds[k] }

// found is a value before overlaps are resolved; start and end are
// offsets into the original text.
type found struct {
	v          Value
	start, end int
	prio       int
}

type extractScratch struct {
	f    folded
	toks []tok
}

var extractPool = sync.Pool{New: func() any { return new(extractScratch) }}

// Extract returns the values in text, ordered by position. Relative dates
// ("morgen", "nächsten Freitag", "in drei Tagen") and dates without a year
// are resolved against ref; with a zero ref they are skipped. Overlapping
// values are resolved: the longest wins, then custom patterns, then phone,
// money, date, time and number.
func (e *Extractor) Extract(text string, ref time.Time) []Value {
	if text == "" {
		return nil
	}
	sc := extractPool.Get().(*extractScratch)
	defer extractPool.Put(sc)
	fold(&sc.f, text, foldText)
	sc.toks = lex(sc.f.b, sc.toks)
	s := &scan{e: e, l: e.lang, toks: sc.toks, ref: ref}

	var all []found
	for pi, p := range e.patterns {
		if !e.wants(p.Kind) {
			continue
		}
		for _, m := range p.Regexp.FindAllStringSubmatchIndex(text, -1) {
			if m[0] == m[1] {
				continue
			}
			groups := make([]string, len(m)/2)
			for g := range groups {
				if m[2*g] >= 0 {
					groups[g] = text[m[2*g]:m[2*g+1]]
				}
			}
			var custom any = groups[0]
			if p.Convert != nil {
				v, ok := p.Convert(groups)
				if !ok {
					continue
				}
				custom = v
			}
			all = append(all, found{v: Value{Kind: p.Kind, Custom: custom}, start: m[0], end: m[1], prio: pi})
		}
	}
	base := len(e.patterns)
	if e.wants(KindPhone) && e.phone.Pattern != nil {
		for _, m := range e.phone.Pattern.FindAllStringIndex(text, -1) {
			if m[0] < m[1] {
				all = append(all, found{v: Value{Kind: KindPhone, Phone: phoneDigits(text[m[0]:m[1]])},
					start: m[0], end: m[1], prio: base})
			}
		}
	}
	for i := range s.toks {
		for k, kind := range builtinKinds {
			if !e.wants(kind) {
				continue
			}
			var vs []tokValue
			switch kind {
			case KindPhone:
				if e.phone.Pattern == nil {
					vs = s.phone(i)
				}
			case KindMoney:
				vs = s.money(i)
			case KindDate:
				vs = s.date(i)
			case KindTime:
				vs = s.clock(i)
			case KindNumber:
				vs = s.number(i)
			}
			for _, tv := range vs {
				if last := s.toks[tv.end-1]; last.kind == tokNum && tv.end < len(s.toks) &&
					s.toks[tv.end].space == 0 && s.toks[tv.end].kind != tokPunct {
					continue // "3.4.2026bis"
				}
				tv.v.Kind = kind
				start := int(sc.f.from[s.toks[i].start])
				end := int(sc.f.to[s.toks[tv.end-1].end-1])
				all = append(all, found{v: tv.v, start: start, end: end, prio: base + k})
			}
		}
	}
	return resolveValues(text, all)
}

func resolveValues(text string, all []found) []Value {
	if len(all) == 0 {
		return nil
	}
	sort.SliceStable(all, func(i, j int) bool {
		a, b := &all[i], &all[j]
		if la, lb := a.end-a.start, b.end-b.start; la != lb {
			return la > lb
		}
		if a.prio != b.prio {
			return a.prio < b.prio
		}
		return a.start < b.start
	})
	var taken [][2]int
	var keep []found
	for _, f := range all {
		k := sort.Search(len(taken), func(k int) bool { return taken[k][0] >= f.end })
		if k > 0 && taken[k-1][1] > f.start {
			continue
		}
		taken = append(taken, [2]int{})
		copy(taken[k+1:], taken[k:])
		taken[k] = [2]int{f.start, f.end}
		keep = append(keep, f)
	}
	sort.Slice(keep, func(i, j int) bool { return keep[i].start < keep[j].start })
	out := make([]Value, len(keep))
	rc := runeCounter{text: text}
	for i, f := range keep {
		v := f.v
		v.Start, v.End, v.Text = f.start, f.end, text[f.start:f.end]
		v.RuneStart = rc.at(f.start)
		v.RuneEnd = rc.at(f.end)
		out[i] = v
	}
	return out
}

// scan holds the tokens of one text for the recognizers. Each recognizer
// looks at the tokens from position i on and returns values with the
// token index after their end.
type scan struct {
	e    *Extractor
	l    *lang
	toks []tok
	ref  time.Time
}

type tokValue struct {
	v   Value
	end int
}

// is reports whether token i exists and is s.
func (s *scan) is(i int, str string) bool { return i < len(s.toks) && s.toks[i].s == str }

// tight reports whether token i exists and follows the previous one
// without white space.
func (s *scan) tight(i int) bool { return i < len(s.toks) && s.toks[i].space == 0 }

// near reports whether token i exists on the same line.
func (s *scan) near(i int) bool { return i < len(s.toks) && !s.toks[i].nl }

func (s *scan) words(i int) []string {
	n := min(len(s.toks)-i, 8)
	w := make([]string, n)
	for k := range w {
		w[k] = s.toks[i+k].s
	}
	return w
}
