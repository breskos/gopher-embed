package match

import "sort"

// period says which half of the day words after a time choose.
type period int

const (
	noPeriod period = iota
	periodAM
	periodPM
	periodNight
)

// periodAt reads "abends", "pm", "in the morning" at token i.
func (s *scan) periodAt(i int) (period, int) {
	if i >= len(s.toks) || s.toks[i].nl {
		return noPeriod, 0
	}
	best, p := 0, noPeriod
	for _, c := range []struct {
		ph phrases
		p  period
	}{{s.l.am, periodAM}, {s.l.pm, periodPM}, {s.l.nt, periodNight}} {
		if k := c.ph.match(s.toks, i); k > best {
			best, p = k, c.p
		}
	}
	return p, best
}

// hourAt reads an hour from 0 to 24 in digits or words at token i.
func (s *scan) hourAt(i int) (h, end int, digits, ok bool) {
	if i >= len(s.toks) {
		return 0, 0, false, false
	}
	if s.toks[i].kind == tokNum {
		if len(s.toks[i].s) > 2 {
			return 0, 0, false, false
		}
		n, _ := s.digitNumber(i)
		if n.end != i+1 || n.whole > 24 {
			return 0, 0, false, false
		}
		return int(n.whole), i + 1, true, true
	}
	n, ok := s.wordNumber(i, false)
	if !ok && s.l.one[s.toks[i].s] && s.l.oclock.match(s.toks, i+1) > 0 {
		// "ein Uhr"
		n, ok = num{v: 1, whole: 1, end: i + 1}, true
	}
	if !ok || n.whole > 24 {
		return 0, 0, false, false
	}
	return int(n.whole), n.end, false, true
}

// readings returns the times in minutes for hour h and minute m: with a
// period one reading, else two if the hour may be on either half of the
// day (MAT-022).
func readings(h, m int, p period, ambiguous bool) []int {
	switch p {
	case periodAM:
		if h == 12 {
			h = 0
		}
	case periodPM:
		if h < 12 {
			h += 12
		}
	case periodNight:
		if h >= 6 && h < 12 {
			h += 12
		} else if h == 12 {
			h = 0
		}
	}
	base := ((h*60+m)%1440 + 1440) % 1440
	if p != noPeriod || !ambiguous || h > 12 {
		return []int{base}
	}
	r := []int{base, (base + 720) % 1440}
	sort.Ints(r)
	return r
}

// clock recognizes times of day (MAT-020, MAT-022): "19:30", "19.30 Uhr",
// "19 Uhr 30", "um sieben", "halb acht", "Viertel nach sieben", "zehn vor
// halb acht", "Mitternacht"; English "7:30 pm", "half past seven", "at
// noon".
func (s *scan) clock(i int) []tokValue {
	l := s.l
	j, at := i, false
	if k := l.at.match(s.toks, j); k > 0 && s.near(j+k) {
		j, at = j+k, true
	}
	if k := l.midnight.match(s.toks, j); k > 0 {
		return []tokValue{{v: Value{Minutes: []int{0}}, end: j + k}}
	}
	if k := l.noon.match(s.toks, j); k > 0 {
		return []tokValue{{v: Value{Minutes: []int{720}}, end: j + k}}
	}
	if v, ok := s.fraction(j); ok {
		return []tokValue{v}
	}
	if j >= len(s.toks) || (j == i && s.glued(i)) {
		return nil
	}
	// H:MM and H.MM
	if t := s.toks[j]; t.kind == tokNum && len(t.s) <= 2 && j+2 < len(s.toks) &&
		(s.is(j+1, ":") || s.is(j+1, ".")) && s.tight(j+1) && s.tight(j+2) &&
		s.toks[j+2].kind == tokNum && len(s.toks[j+2].s) == 2 {
		h, _ := s.digitNumber(j)
		mn, _ := s.digitNumber(j + 2)
		if h.whole <= 24 && mn.whole < 60 {
			e := j + 3
			oc := l.oclock.match(s.toks, e)
			e += oc
			p, pk := s.periodAt(e)
			if s.toks[j+1].s == "." && oc == 0 && pk == 0 {
				return nil // "12.30" alone is no time
			}
			if oc == 0 && s.is(j+3, ":") && s.tight(j+3) {
				return nil // "1:30:45"
			}
			if s.tight(e) && e < len(s.toks) && s.toks[e].kind == tokNum {
				return nil
			}
			return []tokValue{{v: Value{Minutes: readings(int(h.whole), int(mn.whole), p, !l.clock24)}, end: e + pk}}
		}
	}
	h, e, digits, ok := s.hourAt(j)
	if !ok {
		return nil
	}
	if oc := l.oclock.match(s.toks, e); oc > 0 && s.near(e) {
		e += oc
		m := 0
		if mn, ok := s.numberAt(e, false); ok && s.near(e) && mn.isInt() && mn.whole < 60 && mn.whole > 0 &&
			(mn.end-e == 1 || !mn.digits) && !s.measureAt(mn.end) {
			m, e = int(mn.whole), mn.end
		}
		p, pk := s.periodAt(e)
		return []tokValue{{v: Value{Minutes: readings(h, m, p, !(digits && l.clock24))}, end: e + pk}}
	}
	if p, pk := s.periodAt(e); pk > 0 {
		return []tokValue{{v: Value{Minutes: readings(h, 0, p, true)}, end: e + pk}}
	}
	if at && !s.measureAt(e) {
		return []tokValue{{v: Value{Minutes: readings(h, 0, noPeriod, true)}, end: e}}
	}
	return nil
}

// measureAt reports whether token i makes the number before it an amount
// or a measure rather than a time ("um 10 Prozent", "um 5 Euro").
func (s *scan) measureAt(i int) bool {
	if i >= len(s.toks) {
		return false
	}
	t := s.toks[i]
	if t.s == "%" || (t.s == s.l.decimal && t.space == 0 && s.tight(i+1) && i+1 < len(s.toks) && s.toks[i+1].kind == tokNum) {
		return true
	}
	if _, k := s.currencyAt(s.l.curWord, i); k > 0 {
		return true
	}
	if _, k := s.currencyAt(s.l.curSymbol, i); k > 0 {
		return true
	}
	if _, k := s.currencyAt(s.l.curMinor, i); k > 0 {
		return true
	}
	for _, u := range s.l.units {
		if u.match(s.toks, i) > 0 {
			return true
		}
	}
	return s.l.measures.match(s.toks, i) > 0
}

// fraction reads times relative to an hour: "halb acht", "dreiviertel
// acht", "Viertel nach sieben", "zehn vor acht", "fünf vor halb acht",
// "half past seven", "quarter to eight".
func (s *scan) fraction(j int) (tokValue, bool) {
	l := s.l
	finish := func(h, m, e int, amb bool) (tokValue, bool) {
		p, pk := s.periodAt(e)
		return tokValue{v: Value{Minutes: readings(h, m, p, amb)}, end: e + pk}, true
	}
	if k := l.threeQuart.match(s.toks, j); k > 0 {
		if h, e, digits, ok := s.hourAt(j + k); ok && h > 0 && s.near(j+k) {
			return finish(h-1, 45, e, !(digits && h > 12))
		}
		return tokValue{}, false
	}
	if k := l.half.match(s.toks, j); k > 0 && l.past.match(s.toks, j+k) == 0 {
		if h, e, digits, ok := s.hourAt(j + k); ok && (h > 0 || !l.halfBefore) && s.near(j+k) {
			if l.halfBefore {
				return finish(h-1, 30, e, !(digits && h > 12))
			}
			return finish(h, 30, e, !(digits && h > 12))
		}
		return tokValue{}, false
	}
	// minutes past/to [half] hour
	mins, k := 0, 0
	if q := l.quarter.match(s.toks, j); q > 0 {
		mins, k = 15, q
	} else if hf := l.half.match(s.toks, j); hf > 0 {
		mins, k = 30, hf
	} else if n, ok := s.numberAt(j, false); ok && n.isInt() && n.whole >= 1 && n.whole < 30 &&
		(!n.digits || n.end == j+1) {
		mins, k = int(n.whole), n.end-j
	} else {
		return tokValue{}, false
	}
	e := j + k
	e += l.minuteWords.match(s.toks, e)
	if !s.near(e) {
		return tokValue{}, false
	}
	dir := 0
	if d := l.past.match(s.toks, e); d > 0 {
		dir, e = 1, e+d
	} else if d := l.to.match(s.toks, e); d > 0 {
		dir, e = -1, e+d
	} else {
		return tokValue{}, false
	}
	halfRef := false
	if l.halfBefore && mins < 30 {
		if hf := l.half.match(s.toks, e); hf > 0 {
			halfRef, e = true, e+hf
		}
	}
	h, e2, digits, ok := s.hourAt(e)
	if !ok || (halfRef && h == 0) || !s.near(e) {
		return tokValue{}, false
	}
	amb := !(digits && h > 12)
	switch {
	case halfRef:
		return finish(h-1, 30+dir*mins, e2, amb)
	case dir > 0:
		return finish(h, mins, e2, amb)
	default:
		return finish(h-1, 60-mins, e2, amb)
	}
}
