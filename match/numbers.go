package match

import (
	"math"
	"strconv"
)

// num is a number read from the tokens.
type num struct {
	v      float64
	whole  int64
	frac   string // digits after the decimal separator
	end    int    // token index after the number
	digits bool   // written with digits
}

func (n num) isInt() bool { return n.frac == "" && n.v == math.Trunc(n.v) }

// digitNumber reads a number written with digits at token i, with group
// and decimal separators of the language ("1.234,5").
func (s *scan) digitNumber(i int) (num, bool) {
	if i >= len(s.toks) || s.toks[i].kind != tokNum {
		return num{}, false
	}
	whole := s.toks[i].s
	j := i + 1
	if g := s.l.group; g != "" && len(whole) <= 3 {
		for s.is(j, g) && s.tight(j) && j+1 < len(s.toks) && s.toks[j+1].kind == tokNum &&
			s.tight(j+1) && len(s.toks[j+1].s) == 3 {
			whole += s.toks[j+1].s
			j += 2
		}
	}
	frac := ""
	if d := s.l.decimal; d != "" && s.is(j, d) && s.tight(j) && j+1 < len(s.toks) &&
		s.toks[j+1].kind == tokNum && s.tight(j+1) {
		frac = s.toks[j+1].s
		j += 2
	}
	if len(whole) > 15 || len(frac) > 15 {
		return num{}, false
	}
	w, err := strconv.ParseInt(whole, 10, 64)
	if err != nil {
		return num{}, false
	}
	v := float64(w)
	if frac != "" {
		f, _ := strconv.ParseFloat("0."+frac, 64)
		v += f
	}
	return num{v: v, whole: w, frac: frac, end: j, digits: true}, true
}

// wordNumber reads a number written in words at token i; with articles,
// "ein"/"a" count as 1.
func (s *scan) wordNumber(i int, articles bool) (num, bool) {
	if i >= len(s.toks) || s.toks[i].kind != tokWord {
		return num{}, false
	}
	if v, n := s.l.parseNumber(s.words(i)); n > 0 {
		return num{v: float64(v), whole: v, end: i + n}, true
	}
	if articles && s.l.one[s.toks[i].s] {
		return num{v: 1, whole: 1, end: i + 1}, true
	}
	return num{}, false
}

// numberAt reads a number in digits or words.
func (s *scan) numberAt(i int, articles bool) (num, bool) {
	if n, ok := s.digitNumber(i); ok {
		return n, true
	}
	return s.wordNumber(i, articles)
}

// glued reports whether token i continues what stands before it: a word
// ("A4") or a number ("5" in "1,5" or "12:30").
func (s *scan) glued(i int) bool {
	if i == 0 || i >= len(s.toks) || s.toks[i].space > 0 {
		return false
	}
	prev := s.toks[i-1]
	if prev.kind == tokWord {
		return true
	}
	return prev.kind == tokPunct && prev.space == 0 && i >= 2 && s.toks[i-2].kind == tokNum &&
		s.toks[i].kind == tokNum && (prev.s == "." || prev.s == "," || prev.s == ":" || prev.s == "/")
}

// number recognizes numbers in digits and simple number words (MAT-020).
func (s *scan) number(i int) []tokValue {
	if s.glued(i) {
		return nil
	}
	n, ok := s.numberAt(i, false)
	if !ok {
		return nil
	}
	return []tokValue{{v: Value{Number: n.v}, end: n.end}}
}
