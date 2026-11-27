package match

import "math"

// currencyAt returns the currency named by the longest phrase of list at
// token i, and the number of tokens.
func (s *scan) currencyAt(list []phraseRef, i int) (int, int) {
	best, cur := 0, -1
	for _, p := range list {
		if len(p.words) <= best || i+len(p.words) > len(s.toks) {
			continue
		}
		ok := true
		for k, w := range p.words {
			if s.toks[i+k].s != w || (k > 0 && s.toks[i+k].nl) {
				ok = false
				break
			}
		}
		if ok {
			best, cur = len(p.words), p.index
		}
	}
	return cur, best
}

// dash skips the German ",-" or ",–" after a whole amount ("12,- €").
func (s *scan) dash(j int) int {
	if !s.is(j, ",") || !s.tight(j) || !s.tight(j+1) {
		return j
	}
	switch s.toks[j+1].s {
	case "-", "–", "—":
		if s.is(j+2, "-") && s.tight(j+2) {
			return j + 3
		}
		return j + 2
	}
	return j
}

// money recognizes amounts (MAT-020): "12,50 €", "€12.50", "12 Euro 50",
// "12 Euro und 50 Cent", "50 Cent", "zwölf Euro".
func (s *scan) money(i int) []tokValue {
	l := s.l
	if c, k := s.currencyAt(l.curSymbol, i); k > 0 {
		n, ok := s.digitNumber(i + k)
		if !ok || !s.near(i+k) || s.toks[i+k].space > 1 {
			return nil
		}
		return s.amount(c, math.Round(n.v*float64(l.currencies[c].Minor)), s.dash(n.end))
	}
	if s.glued(i) {
		return nil
	}
	n, ok := s.numberAt(i, true)
	if !ok {
		return nil
	}
	j := n.end
	if n.digits {
		j = s.dash(j)
	}
	if !s.near(j) || (j < len(s.toks) && s.toks[j].space > 1) {
		return nil
	}
	if c, k := s.currencyAt(l.curSymbol, j); k > 0 {
		return s.amount(c, math.Round(n.v*float64(l.currencies[c].Minor)), j+k)
	}
	if c, k := s.currencyAt(l.curWord, j); k > 0 {
		cents := math.Round(n.v * float64(l.currencies[c].Minor))
		j += k
		// A minor amount may follow: "12 Euro 50", "12 Euro und 50 Cent".
		m, and := j, false
		if s.isAnd(m) && s.near(m) {
			m, and = m+1, true
		}
		if mn, ok := s.numberAt(m, false); ok && s.near(m) && mn.isInt() && mn.whole < l.currencies[c].Minor {
			if c2, k2 := s.currencyAt(l.curMinor, mn.end); k2 > 0 && c2 >= 0 && s.near(mn.end) {
				return s.amount(c, cents+float64(mn.whole), mn.end+k2)
			}
			if !and && (mn.end >= len(s.toks) || s.toks[mn.end].kind != tokWord || s.isAnd(mn.end)) {
				return s.amount(c, cents+float64(mn.whole), mn.end)
			}
		}
		return s.amount(c, cents, j)
	}
	if c, k := s.currencyAt(l.curMinor, j); k > 0 && n.isInt() {
		return s.amount(c, float64(n.whole), j+k)
	}
	return nil
}

func (s *scan) isAnd(i int) bool { return s.l.and.match(s.toks, i) == 1 }

func (s *scan) amount(c int, cents float64, end int) []tokValue {
	if cents > 1e17 {
		return nil
	}
	cur := s.l.currencies[c]
	return []tokValue{{v: Value{Cents: int64(cents), Currency: cur.Code, Number: cents / float64(cur.Minor)}, end: end}}
}
