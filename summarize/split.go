package summarize

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Language selects the rules for sentence splitting (SUM-001, SUM-003).
type Language string

// The languages of OFE-08.
const (
	German  Language = "de"
	English Language = "en"
)

// Sentence is one sentence of a text. Start and End are byte offsets,
// RuneStart and RuneEnd rune offsets into the text; Text is text[Start:End]
// without the surrounding white space.
type Sentence struct {
	Text               string
	Start, End         int
	RuneStart, RuneEnd int
}

// SplitOptions configure a Splitter.
type SplitOptions struct {
	// Language gives the abbreviations; "" means German.
	Language Language
	// Abbreviations are added to the built-in list, without the final dot
	// ("Hrsg", "e.g"). They are case-sensitive, as written.
	Abbreviations []string
}

// Splitter splits texts into sentences (SUM-001 ff.). It is immutable and
// safe for concurrent use.
type Splitter struct {
	abbr map[string]bool
}

// NewSplitter returns a splitter for a language.
func NewSplitter(opts SplitOptions) (*Splitter, error) {
	lang := opts.Language
	if lang == "" {
		lang = German
	}
	list, ok := abbreviations[lang]
	if !ok {
		return nil, fmt.Errorf("%w: language %q", ErrInvalid, lang)
	}
	s := &Splitter{abbr: make(map[string]bool, len(list)+len(opts.Abbreviations))}
	for _, a := range list {
		s.abbr[a] = true
	}
	for _, a := range opts.Abbreviations {
		s.abbr[strings.TrimSuffix(a, ".")] = true
	}
	return s, nil
}

// abbreviations lists abbreviations that end with a dot without ending a
// sentence (SUM-002), by language. Entries are written without the dot.
var abbreviations = map[Language][]string{
	German: {
		"z.B", "d.h", "u.a", "u.U", "z.T", "z.Zt", "usw", "etc", "bzw", "ca", "Dr", "Prof", "Nr", "Hr", "Fr",
		"Frl", "St", "Str", "Ing", "Tel", "evtl", "vgl", "inkl", "exkl", "max", "min", "Mio", "Mrd", "Jh",
		"Abs", "Bd", "Hrsg", "geb", "gem", "ggf", "sog", "Std", "Min", "Sek", "Jan", "Feb", "Mrz", "Apr",
		"Jun", "Jul", "Aug", "Sep", "Sept", "Okt", "Nov", "Dez", "Mo", "Di", "Mi", "Do", "Sa", "So", "Abb",
		"Kap", "Ges", "Ltd", "GmbH", "AG", "vs", "bspw", "allg", "geh", "Lfg", "ugs",
	},
	English: {
		"e.g", "i.e", "etc", "vs", "Mr", "Mrs", "Ms", "Dr", "Prof", "Jr", "Sr", "St", "Inc", "Ltd", "Co",
		"approx", "dept", "fig", "no", "vol", "pp", "U.S", "U.K", "Corp", "Gen", "Sgt", "Capt",
		"Lt", "Col", "Rev", "Ph.D", "M.D", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
		"oct", "nov", "dec",
	},
}

// Split returns the sentences of text in order. Line breaks always end a
// sentence, so that lists and short lines stay apart. White space around
// sentences is dropped; empty text gives no sentences.
func (s *Splitter) Split(text string) []Sentence {
	var out []Sentence
	rc := runeCounter{text: text}
	start := -1 // byte offset of the first rune of the current sentence
	emit := func(end int) {
		if start < 0 {
			return
		}
		seg := text[start:end]
		lead := len(seg) - len(strings.TrimLeftFunc(seg, unicode.IsSpace))
		trimmed := strings.TrimRightFunc(seg[lead:], unicode.IsSpace)
		if trimmed != "" {
			from := start + lead
			to := from + len(trimmed)
			out = append(out, Sentence{Text: trimmed, Start: from, End: to,
				RuneStart: rc.at(from), RuneEnd: rc.at(to)})
		}
		start = -1
	}
	i := 0
	for i < len(text) {
		r, size := utf8.DecodeRuneInString(text[i:])
		if start < 0 && !unicode.IsSpace(r) {
			start = i
		}
		switch {
		case r == '\n' || r == '\r' || r == 0x2028 || r == 0x2029:
			emit(i)
			i += size
			continue
		case r == '.' || r == '!' || r == '?' || r == '…':
			end := i + size
			// Repeated terminators and dots ("!!", "...") belong together.
			for end < len(text) && (text[end] == '.' || text[end] == '!' || text[end] == '?') {
				end++
			}
			if r == '…' {
				end = i + size
			}
			// Closing quotes and brackets stay with the sentence.
			close := end
			for close < len(text) {
				c, cs := utf8.DecodeRuneInString(text[close:])
				if !strings.ContainsRune("\"'“”‘’»«‚„)]", c) {
					break
				}
				close += cs
			}
			if close < len(text) {
				c, _ := utf8.DecodeRuneInString(text[close:])
				if !unicode.IsSpace(c) {
					i = close
					continue
				}
			}
			if s.boundary(text, i, end, close, r) {
				emit(close)
			}
			i = close
			continue
		}
		i += size
	}
	emit(len(text))
	return out
}

// boundary decides whether the terminator r at text[i:end] (followed by
// closing quotes up to close) ends a sentence.
func (s *Splitter) boundary(text string, i, end, close int, r rune) bool {
	next, ok := nextWord(text, close)
	if !ok {
		return true // end of text
	}
	if r == '!' || r == '?' {
		return true
	}
	// A dot after a word: abbreviation or initial.
	word := wordBefore(text, i)
	if word != "" {
		if s.abbr[word] {
			return false
		}
		// "z. B." with a space: a single letter followed by a single capital
		// letter and a dot.
		if utf8.RuneCountInString(word) == 1 && isInitialNext(next) {
			return false
		}
		if utf8.RuneCountInString(word) == 1 && unicode.IsUpper([]rune(word)[0]) {
			return false // initial: "J. Müller"
		}
	}
	// A dot after a number: an ordinal ("am 3. April") or a number in a
	// sentence ("3. platz") is no end when a lower-case word or a month
	// follows.
	if isDigits(word) && (unicode.IsLower(firstRune(next)) || isMonth(next)) {
		return false
	}
	// A new sentence starts with a capital, a digit or an opening quote;
	// anything else continues the sentence.
	first := firstRune(next)
	switch {
	case unicode.IsUpper(first), unicode.IsDigit(first):
		return true
	case strings.ContainsRune("„\"'«‚‘([{—–-*•", first):
		return true
	}
	return false
}

// wordBefore returns the run of letters, digits and inner dots before the
// dot at text[i]: "z.B" for "z.B.", "3" for "3.", "" if there is none.
func wordBefore(text string, i int) string {
	j := i
	for j > 0 {
		r, size := utf8.DecodeLastRuneInString(text[:j])
		if !(unicode.IsLetter(r) || unicode.IsDigit(r) || r == '.') {
			break
		}
		j -= size
	}
	w := strings.TrimLeft(text[j:i], ".")
	return w
}

// isInitialNext reports whether the text starts with one letter and a dot,
// as in "B." after "z.".
func isInitialNext(s string) bool {
	r, size := utf8.DecodeRuneInString(s)
	return unicode.IsLetter(r) && strings.HasPrefix(s[size:], ".")
}

// nextWord returns the text after the white space that starts at i.
func nextWord(text string, i int) (string, bool) {
	rest := strings.TrimLeftFunc(text[i:], unicode.IsSpace)
	return rest, rest != ""
}

func firstRune(s string) rune {
	r, _ := utf8.DecodeRuneInString(s)
	return r
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.IsDigit(r) {
			return false
		}
	}
	return true
}

var monthNames = []string{"januar", "jänner", "februar", "märz", "april", "mai", "juni", "juli", "august",
	"september", "oktober", "november", "dezember", "january", "february", "march", "may", "june", "july",
	"october", "december"}

// isMonth reports whether the text starts with a month name, so that
// "3. April" does not end a sentence.
func isMonth(s string) bool {
	// Only the next word matters; the rest of the text may be long.
	s = strings.TrimLeftFunc(s, func(r rune) bool { return !unicode.IsLetter(r) })
	if j := strings.IndexFunc(s[:min(len(s), 16)], func(r rune) bool { return !unicode.IsLetter(r) }); j >= 0 {
		s = s[:j]
	} else {
		s = s[:min(len(s), 16)]
	}
	word := strings.ToLower(s)
	for _, m := range monthNames {
		if word == m {
			return true
		}
	}
	return false
}

// runeCounter converts increasing byte offsets to rune offsets.
type runeCounter struct {
	text      string
	byteAt, n int
}

func (c *runeCounter) at(off int) int {
	if off < c.byteAt {
		c.byteAt, c.n = 0, 0
	}
	c.n += utf8.RuneCountInString(c.text[c.byteAt:off])
	c.byteAt = off
	return c.n
}
