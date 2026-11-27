package tokenize

import "unicode/utf8"

// decodeText turns text into runes. Invalid UTF-8 is replaced by U+FFFD
// following the "maximal subpart" practice of the Unicode standard, which is
// what Python's bytes.decode("utf-8", errors="replace") does: a truncated
// but otherwise valid sequence becomes one replacement character, every
// other invalid byte one each (TOK-032).
//
// byteOff[i] is the byte offset of rune i in text; byteOff[len(runes)] is
// len(text).
func decodeText(text string) (runes []rune, byteOff []int) {
	runes = make([]rune, 0, len(text))
	byteOff = make([]int, 0, len(text)+1)
	for i := 0; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		if r == utf8.RuneError && size <= 1 {
			size = maximalSubpart(text[i:])
		}
		runes = append(runes, r)
		byteOff = append(byteOff, i)
		i += size
	}
	byteOff = append(byteOff, len(text))
	return runes, byteOff
}

// maximalSubpart returns the length of the invalid sequence at the start of
// s that is replaced by a single U+FFFD (at least 1).
func maximalSubpart(s string) int {
	b0 := s[0]
	var need int
	lo, hi := byte(0x80), byte(0xBF) // valid range of the second byte
	switch {
	case b0 >= 0xC2 && b0 <= 0xDF:
		need = 1
	case b0 == 0xE0:
		need, lo = 2, 0xA0
	case b0 >= 0xE1 && b0 <= 0xEC, b0 == 0xEE, b0 == 0xEF:
		need = 2
	case b0 == 0xED:
		need, hi = 2, 0x9F
	case b0 == 0xF0:
		need, lo = 3, 0x90
	case b0 >= 0xF1 && b0 <= 0xF3:
		need = 3
	case b0 == 0xF4:
		need, hi = 3, 0x8F
	default:
		return 1
	}
	n := 1
	for k := 0; k < need && n < len(s); k++ {
		c := s[n]
		if k == 0 {
			if c < lo || c > hi {
				break
			}
		} else if c < 0x80 || c > 0xBF {
			break
		}
		n++
	}
	return n
}
