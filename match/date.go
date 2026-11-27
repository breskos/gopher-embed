package match

import "time"

// date recognizes dates (MAT-020): "2026-04-03", "3.4.2026", "3.4.",
// "3. April 2026", "April 3rd, 2026", and, against the reference date,
// "morgen", "nächsten Freitag", "in drei Tagen", "vor einer Woche".
func (s *scan) date(i int) []tokValue {
	l := s.l
	j := i
	if k := l.on.match(s.toks, j); k > 0 && s.near(j+k) {
		j += k
	}
	if s.glued(j) {
		return nil
	}
	for _, f := range []func(int) (time.Time, int, bool){s.isoDate, s.numericDate, s.wordDate} {
		if d, e, ok := f(j); ok {
			return []tokValue{{v: Value{Date: d}, end: e}}
		}
	}
	if s.ref.IsZero() {
		return nil
	}
	if j == i {
		if d, e, ok := s.relativeDay(i); ok {
			return []tokValue{{v: Value{Date: d}, end: e}}
		}
	}
	if d, e, ok := s.weekday(j); ok {
		return []tokValue{{v: Value{Date: d}, end: e}}
	}
	if j == i {
		if d, e, ok := s.offsetDate(i); ok {
			return []tokValue{{v: Value{Date: d}, end: e}}
		}
	}
	return nil
}

func (s *scan) loc() *time.Location {
	if s.ref.IsZero() {
		return time.UTC
	}
	return s.ref.Location()
}

// today is the reference date at midnight.
func (s *scan) today() time.Time {
	y, m, d := s.ref.Date()
	return time.Date(y, m, d, 0, 0, 0, 0, s.ref.Location())
}

// makeDate checks and builds a date; year 0 means the reference year.
func (s *scan) makeDate(y, m, d int) (time.Time, bool) {
	if y == 0 {
		if s.ref.IsZero() {
			return time.Time{}, false
		}
		y = s.ref.Year()
	}
	if m < 1 || m > 12 || d < 1 || d > 31 || y < 1 || y > 9999 {
		return time.Time{}, false
	}
	t := time.Date(y, time.Month(m), d, 0, 0, 0, 0, s.loc())
	if t.Day() != d {
		return time.Time{}, false // 31 April
	}
	return t, true
}

// smallNum reads a number of 1 or 2 digits at token i.
func (s *scan) smallNum(i int) (int, bool) {
	if i >= len(s.toks) || s.toks[i].kind != tokNum || len(s.toks[i].s) > 2 {
		return 0, false
	}
	n, _ := s.digitNumber(i)
	return int(n.whole), true
}

// year reads a year of 4 digits, or 2 digits meaning 20xx if short is set.
func (s *scan) year(i int, short bool) (int, bool) {
	if i >= len(s.toks) || s.toks[i].kind != tokNum {
		return 0, false
	}
	t := s.toks[i].s
	n, _ := s.digitNumber(i)
	switch {
	case len(t) == 4 && n.end == i+1:
		return int(n.whole), true
	case len(t) == 2 && short:
		return 2000 + int(n.whole), true
	}
	return 0, false
}

func (s *scan) isoDate(j int) (time.Time, int, bool) {
	y, ok := s.year(j, false)
	if !ok || !s.is(j+1, "-") || !s.tight(j+1) || !s.tight(j+2) || !s.is(j+3, "-") || !s.tight(j+3) || !s.tight(j+4) {
		return time.Time{}, 0, false
	}
	m, ok1 := s.smallNum(j + 2)
	d, ok2 := s.smallNum(j + 4)
	if !ok1 || !ok2 {
		return time.Time{}, 0, false
	}
	t, ok := s.makeDate(y, m, d)
	return t, j + 5, ok
}

// numericDate reads "3.4.2026", "03.04.26" and "3.4." (DMY) or "4/3/2026"
// (MDY, the year is required).
func (s *scan) numericDate(j int) (time.Time, int, bool) {
	sep := s.l.dateSep
	a, ok1 := s.smallNum(j)
	b, ok2 := s.smallNum(j + 2)
	if sep == "" || !ok1 || !ok2 || !s.is(j+1, sep) || !s.tight(j+1) || !s.tight(j+2) {
		return time.Time{}, 0, false
	}
	d, m := a, b
	if s.l.dateOrder == "MDY" {
		d, m = b, a
	}
	e, y := j+3, 0
	if s.is(e, sep) && s.tight(e) {
		e++
		if yy, ok := s.year(e, true); ok && s.tight(e) {
			y, e = yy, e+1
		}
	}
	if y == 0 && (s.l.dateOrder == "MDY" || e == j+3) {
		return time.Time{}, 0, false
	}
	if e < len(s.toks) && s.tight(e) && s.toks[e].kind == tokNum {
		return time.Time{}, 0, false
	}
	t, ok := s.makeDate(y, m, d)
	return t, e, ok
}

// monthAt reads a month name at token i, with a dot after an
// abbreviation.
func (s *scan) monthAt(i int) (int, int, bool) {
	if i >= len(s.toks) || s.toks[i].kind != tokWord {
		return 0, 0, false
	}
	m, ok := s.l.months[s.toks[i].s]
	if !ok {
		return 0, 0, false
	}
	e := i + 1
	if s.l.monthAbbr[s.toks[i].s] && s.is(e, ".") && s.tight(e) {
		e++
	}
	return m, e, true
}

// yearAfter reads an optional year after a date: "3. April 2026",
// "April 3, 2026".
func (s *scan) yearAfter(e int) (int, int) {
	k := e
	if s.is(k, ",") && s.tight(k) {
		k++
	}
	if y, ok := s.year(k, false); ok && s.near(k) && !(s.is(k+1, "-") && s.tight(k+1) && s.tight(k+2)) {
		return y, k + 1
	}
	return 0, e
}

// wordDate reads "3. April 2026" (German) and "April 3rd, 2026", "3rd of
// April" (English).
func (s *scan) wordDate(j int) (time.Time, int, bool) {
	l := s.l
	if d, ok := s.smallNum(j); ok {
		e := j + 1
		switch {
		case l.ordinalDot:
			if !s.is(e, ".") || !s.tight(e) {
				return time.Time{}, 0, false
			}
			e++
		case e < len(s.toks) && l.ordinals[s.toks[e].s] && s.tight(e):
			e++
		}
		if !l.ordinalDot && s.is(e, "of") {
			e++
		}
		m, e2, ok := s.monthAt(e)
		if !ok || !s.near(e) {
			return time.Time{}, 0, false
		}
		y, e3 := s.yearAfter(e2)
		t, ok := s.makeDate(y, m, d)
		return t, e3, ok
	}
	if l.ordinalDot {
		return time.Time{}, 0, false
	}
	m, e, ok := s.monthAt(j)
	if !ok {
		return time.Time{}, 0, false
	}
	d, ok := s.smallNum(e)
	if !ok || !s.near(e) {
		return time.Time{}, 0, false
	}
	e++
	if e < len(s.toks) && l.ordinals[s.toks[e].s] && s.tight(e) {
		e++
	}
	y, e := s.yearAfter(e)
	t, ok := s.makeDate(y, m, d)
	return t, e, ok
}

// relativeDay reads "heute", "morgen", "the day after tomorrow", unless a
// word before gives it another meaning ("am Morgen").
func (s *scan) relativeDay(i int) (time.Time, int, bool) {
	for _, rd := range s.l.relDays {
		k := (phrases{rd.words}).match(s.toks, i)
		if k == 0 {
			continue
		}
		for _, ph := range rd.notAfter {
			if p := i - len(ph); p >= 0 && (phrases{ph}).match(s.toks, p) == len(ph) && !s.toks[i].nl {
				return time.Time{}, 0, false
			}
		}
		return s.today().AddDate(0, 0, rd.offset), i + k, true
	}
	return time.Time{}, 0, false
}

// weekday reads "Freitag", "nächsten Freitag", "letzten Freitag": a bare
// or next weekday is the first one after the reference date, "this" may
// be today, "last" is the latest one before it.
func (s *scan) weekday(j int) (time.Time, int, bool) {
	l := s.l
	q, e := 0, j
	if k := l.next.match(s.toks, e); k > 0 {
		q, e = 1, e+k
	} else if k := l.this.match(s.toks, e); k > 0 {
		q, e = 2, e+k
	} else if k := l.last.match(s.toks, e); k > 0 {
		q, e = 3, e+k
	}
	if e >= len(s.toks) || (e > j && s.toks[e].nl) {
		return time.Time{}, 0, false
	}
	wd, ok := l.weekdays[s.toks[e].s]
	if !ok {
		return time.Time{}, 0, false
	}
	today := s.today()
	cur := int(today.Weekday())
	var days int
	switch q {
	case 0, 1:
		days = (wd - cur + 7) % 7
		if days == 0 {
			days = 7
		}
	case 2:
		days = (wd - cur + 7) % 7
	case 3:
		days = -((cur - wd + 7) % 7)
		if days == 0 {
			days = -7
		}
	}
	return today.AddDate(0, 0, days), e + 1, true
}

// unitAt reads a date unit: 0 day, 1 week, 2 month, 3 year.
func (s *scan) unitAt(i int) (int, int) {
	for u, ph := range s.l.units {
		if k := ph.match(s.toks, i); k > 0 && s.near(i) {
			return u, k
		}
	}
	return -1, 0
}

// offsetDate reads "in drei Tagen", "vor einer Woche", "two weeks ago".
func (s *scan) offsetDate(i int) (time.Time, int, bool) {
	l := s.l
	sign, j := 0, i
	if k := l.in.match(s.toks, j); k > 0 {
		sign, j = 1, j+k
	} else if l.agoFirst {
		if k := l.ago.match(s.toks, j); k > 0 {
			sign, j = -1, j+k
		}
	}
	n, ok := s.numberAt(j, true)
	if !ok || !n.isInt() || n.whole > 10000 || !s.near(j) || (sign == 0 && s.glued(j)) {
		return time.Time{}, 0, false
	}
	u, k := s.unitAt(n.end)
	if u < 0 {
		return time.Time{}, 0, false
	}
	e := n.end + k
	if sign == 0 {
		if l.agoFirst {
			return time.Time{}, 0, false
		}
		k := l.ago.match(s.toks, e)
		if k == 0 || !s.near(e) {
			return time.Time{}, 0, false
		}
		sign, e = -1, e+k
	}
	v := sign * int(n.whole)
	d := s.today()
	switch u {
	case 0:
		d = d.AddDate(0, 0, v)
	case 1:
		d = d.AddDate(0, 0, 7*v)
	case 2:
		d = d.AddDate(0, v, 0)
	case 3:
		d = d.AddDate(v, 0, 0)
	}
	return d, e, true
}
