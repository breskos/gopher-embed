package match

import (
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/breskos/gopher-embed/internal/unicodedata"
)

// folded is a text after folding (MAT-004), with the original byte span of
// every folded byte so that matches map back to the original text.
type folded struct {
	b []byte
	// from and to are the original byte offsets [from, to) of the rune that
	// produced each folded byte.
	from, to []int32
}

func (f *folded) reset() {
	f.b, f.from, f.to = f.b[:0], f.from[:0], f.to[:0]
}

func (f *folded) emit(s string, from, to int) {
	for i := 0; i < len(s); i++ {
		f.b = append(f.b, s[i])
		f.from = append(f.from, int32(from))
		f.to = append(f.to, int32(to))
	}
}

func (f *folded) emitRune(r rune, from, to int) {
	var buf [utf8.UTFMax]byte
	n := utf8.EncodeRune(buf[:], r)
	for i := 0; i < n; i++ {
		f.b = append(f.b, buf[i])
		f.from = append(f.from, int32(from))
		f.to = append(f.to, int32(to))
	}
}

// extend makes the last folded byte also cover the original bytes up to
// to, for marks and soft hyphens that are dropped.
func (f *folded) extend(to int) {
	if n := len(f.to); n > 0 {
		f.to[n-1] = int32(to)
	}
}

// foldMode selects what fold does with separators.
type foldMode int

const (
	// foldNames collapses runs of white space and hyphens to one space,
	// for names (MAT-004).
	foldNames foldMode = iota
	// foldText keeps white space and punctuation unchanged, for patterns.
	foldText
)

// fold appends the folded form of text to f: lower case, ä/ö/ü → ae/oe/ue,
// ß → ss, other diacritics removed (é → e), apostrophes unified. In
// foldNames mode, runs of white space and hyphens become one space.
func fold(f *folded, text string, mode foldMode) {
	f.reset()
	lastSep := false
	for i := 0; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		end := i + size
		switch {
		case r < utf8.RuneSelf && r != '-' && !isSpaceASCII(r):
			if 'A' <= r && r <= 'Z' {
				r += 'a' - 'A'
			}
			f.b = append(f.b, byte(r))
			f.from = append(f.from, int32(i))
			f.to = append(f.to, int32(end))
			lastSep = false
		case r == 0xAD: // soft hyphen
			f.extend(end)
		case isSeparator(r):
			if mode == foldText {
				f.emitRune(r, i, end)
				break
			}
			if !lastSep {
				f.emit(" ", i, end)
				lastSep = true
			} else {
				f.extend(end)
			}
		case r == 0x308 && len(f.b) > 0 && takesDiaeresis(f.b[len(f.b)-1]):
			// a + combining diaeresis is written as ä.
			f.emit("e", i, end)
		case unicode.Is(unicode.Mn, r):
			f.extend(end)
		default:
			if s, ok := special[r]; ok {
				f.emit(s, i, end)
			} else {
				f.emitRune(foldRune(r), i, end)
			}
			lastSep = false
		}
		i = end
	}
}

func isSpaceASCII(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f'
}

// isSeparator reports runes that separate the parts of a name: white space
// and hyphens or dashes.
func isSeparator(r rune) bool {
	switch r {
	case '-', 0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212:
		return true
	}
	return unicode.IsSpace(r)
}

func takesDiaeresis(b byte) bool { return b == 'a' || b == 'o' || b == 'u' }

// special lists runes that fold to more than one rune or to something
// NFD does not produce.
var special = map[rune]string{
	'ä': "ae", 'ö': "oe", 'ü': "ue", 'Ä': "ae", 'Ö': "oe", 'Ü': "ue",
	'ß': "ss", 'ẞ': "ss", 'æ': "ae", 'Æ': "ae", 'œ': "oe", 'Œ': "oe",
	'ø': "o", 'Ø': "o", 'ł': "l", 'Ł': "l", 'đ': "d", 'Đ': "d",
	'’': "'", '‘': "'", 'ʼ': "'", '´': "'", '`': "'", '′': "'",
}

var (
	foldOnce  sync.Once
	foldTable map[rune]rune
)

// foldRune lower-cases r and removes diacritics from Latin letters.
func foldRune(r rune) rune {
	foldOnce.Do(buildFoldTable)
	if b, ok := foldTable[r]; ok {
		return b
	}
	return unicode.ToLower(r)
}

// buildFoldTable maps the Latin and Greek letters with diacritics to their
// lower-case base letter, using the canonical decomposition. Cyrillic is
// left alone: й and и are different letters.
func buildFoldTable() {
	foldTable = make(map[rune]rune)
	add := func(lo, hi rune) {
		for r := lo; r <= hi; r++ {
			d := unicodedata.Normalize(unicodedata.NFD, []rune{r})
			if len(d) > 1 && unicode.IsLetter(d[0]) {
				foldTable[r] = unicode.ToLower(d[0])
			}
		}
	}
	add(0xC0, 0x24F)    // Latin-1, Latin Extended-A and B
	add(0x370, 0x3FF)   // Greek
	add(0x1E00, 0x1FFF) // Latin Extended Additional, Greek Extended
}

// foldString folds s for use as a pattern; the boolean is false if
// nothing but separators is left.
func foldString(s string, mode foldMode) (string, bool) {
	var f folded
	fold(&f, s, mode)
	b := f.b
	for len(b) > 0 && b[0] == ' ' {
		b = b[1:]
	}
	for len(b) > 0 && b[len(b)-1] == ' ' {
		b = b[:len(b)-1]
	}
	return string(b), len(b) > 0
}

// isWordRune reports letters and digits; matches must not start or end
// inside a word (MAT-003).
func isWordRune(r rune) bool {
	if r < utf8.RuneSelf {
		return 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z' || '0' <= r && r <= '9'
	}
	return unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.Is(unicode.Mn, r)
}

// wordBefore reports whether b[:i] ends with a word rune.
func wordBefore(b []byte, i int) bool {
	if i == 0 {
		return false
	}
	r, _ := utf8.DecodeLastRune(b[:i])
	return isWordRune(r)
}

// wordAt reports whether b[i:] starts with a word rune.
func wordAt(b []byte, i int) bool {
	if i >= len(b) {
		return false
	}
	r, _ := utf8.DecodeRune(b[i:])
	return isWordRune(r)
}

// runeCounter converts increasing byte offsets of a text to rune offsets.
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
