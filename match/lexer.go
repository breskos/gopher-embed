package match

import (
	"unicode"
	"unicode/utf8"
)

type tokKind uint8

const (
	tokWord tokKind = iota
	tokNum
	tokPunct
)

// tok is one token of a folded text: a word, a run of ASCII digits or one
// other non-space rune.
type tok struct {
	kind tokKind
	s    string
	// start and end are offsets into the folded text.
	start, end int
	// space is the number of white-space runes before the token; nl is
	// true if one of them is a line break.
	space int
	nl    bool
}

// lex splits folded text (foldText mode) into tokens. Letters joined by an
// apostrophe stay one word ("o'clock").
func lex(b []byte, out []tok) []tok {
	out = out[:0]
	space, nl := 0, false
	for i := 0; i < len(b); {
		r, size := utf8.DecodeRune(b[i:])
		switch {
		case unicode.IsSpace(r):
			space++
			if r == '\n' || r == '\r' || r == 0x2028 || r == 0x2029 {
				nl = true
			}
			i += size
			continue
		case '0' <= r && r <= '9':
			j := i + 1
			for j < len(b) && '0' <= b[j] && b[j] <= '9' {
				j++
			}
			out = append(out, tok{kind: tokNum, s: string(b[i:j]), start: i, end: j, space: space, nl: nl})
			i = j
		case isLetter(r):
			j := i + size
			for j < len(b) {
				r2, s2 := utf8.DecodeRune(b[j:])
				if isLetter(r2) {
					j += s2
					continue
				}
				if r2 == '\'' && j+1 < len(b) {
					if r3, _ := utf8.DecodeRune(b[j+1:]); isLetter(r3) {
						j++
						continue
					}
				}
				break
			}
			out = append(out, tok{kind: tokWord, s: string(b[i:j]), start: i, end: j, space: space, nl: nl})
			i = j
		default:
			out = append(out, tok{kind: tokPunct, s: string(b[i : i+size]), start: i, end: i + size, space: space, nl: nl})
			i += size
		}
		space, nl = 0, false
	}
	return out
}

func isLetter(r rune) bool { return unicode.IsLetter(r) || unicode.Is(unicode.Mn, r) }

// phraseTokens folds and splits a phrase from a language table.
func phraseTokens(s string) []string {
	var f folded
	fold(&f, s, foldText)
	toks := lex(f.b, nil)
	out := make([]string, len(toks))
	for i, t := range toks {
		out[i] = t.s
	}
	return out
}
