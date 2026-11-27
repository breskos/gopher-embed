package match

import "strings"

// phone recognizes phone numbers in the built-in format (MAT-020).
func (s *scan) phone(i int) []tokValue {
	p := &s.e.phone
	toks := s.toks
	if s.glued(i) {
		return nil
	}
	var digits strings.Builder
	j := i
	plus := false
	switch {
	case s.is(j, "+") && j+1 < len(toks) && toks[j+1].kind == tokNum && s.tight(j+1):
		plus = true
		j++
	case s.is(j, "(") && j+2 < len(toks) && toks[j+1].kind == tokNum && s.is(j+2, ")") &&
		p.TrunkPrefix != "" && strings.HasPrefix(toks[j+1].s, p.TrunkPrefix) && len(toks[j+1].s) > len(p.TrunkPrefix):
		// "(030) 1234567"
		digits.WriteString(toks[j+1].s)
		j += 3
		if j >= len(toks) || toks[j].kind != tokNum || toks[j].space > 1 || toks[j].nl {
			return nil
		}
	case j < len(toks) && toks[j].kind == tokNum && p.TrunkPrefix != "" &&
		strings.HasPrefix(toks[j].s, p.TrunkPrefix) && len(toks[j].s) > len(p.TrunkPrefix):
	default:
		return nil
	}
	// The first group, then further groups.
	digits.WriteString(toks[j].s)
	j++
	if plus && s.is(j, "(") && s.is(j+1, "0") && s.is(j+2, ")") {
		j += 3 // "+49 (0)30": the trunk prefix is dropped
		if j >= len(toks) || toks[j].kind != tokNum || toks[j].space > 1 {
			return nil
		}
		digits.WriteString(toks[j].s)
		j++
	}
	for j < len(toks) {
		t := toks[j]
		switch {
		case t.kind == tokNum && !t.nl && t.space == 1 && len(t.s) >= 2:
			digits.WriteString(t.s)
			j++
			continue
		case (t.s == "/" || t.s == "-") && t.space <= 1 && !t.nl && j+1 < len(toks) &&
			toks[j+1].kind == tokNum && toks[j+1].space <= 1 && !toks[j+1].nl:
			digits.WriteString(toks[j+1].s)
			j += 2
			continue
		}
		break
	}
	// A phone number does not continue with a decimal separator or a
	// letter ("030 12,50").
	if j < len(toks) && toks[j].space == 0 && (toks[j].kind == tokWord || toks[j].kind == tokNum ||
		(toks[j].s == s.l.decimal && j+1 < len(toks) && toks[j+1].kind == tokNum && toks[j+1].space == 0)) {
		return nil
	}
	d := digits.String()
	if len(d) < p.MinDigits || len(d) > p.MaxDigits {
		return nil
	}
	var norm string
	switch {
	case plus:
		norm = "+" + d
	case strings.HasPrefix(d, "00") && p.TrunkPrefix == "0":
		norm = "+" + d[2:]
	case p.CountryCode != "":
		norm = "+" + p.CountryCode + strings.TrimPrefix(d, p.TrunkPrefix)
	default:
		norm = d
	}
	return []tokValue{{v: Value{Phone: norm}, end: j}}
}

// phoneDigits keeps the digits and a leading + of a phone number.
func phoneDigits(s string) string {
	var b strings.Builder
	for i, r := range s {
		if r >= '0' && r <= '9' || (r == '+' && i == 0) {
			b.WriteRune(r)
		}
	}
	return b.String()
}
