package tokenize

// span is a half-open range [Start, End) of rune indices in the original
// text.
type span struct{ start, end int }

// normString is a normalized text that remembers, for every rune, which
// runes of the original text it came from. It is a port of
// NormalizedString from Hugging Face tokenizers, working on runes instead of
// bytes; the Python reference reports offsets in code points, so both give
// the same results.
type normString struct {
	runes []rune
	align []span
}

func newNormString(rs []rune, offset int) *normString {
	n := &normString{runes: rs, align: make([]span, len(rs))}
	for i := range rs {
		n.align[i] = span{offset + i, offset + i + 1}
	}
	return n
}

// slice returns the runes [i, j) as a new normString sharing no memory with n.
func (n *normString) slice(i, j int) *normString {
	return &normString{
		runes: append([]rune(nil), n.runes[i:j]...),
		align: append([]span(nil), n.align[i:j]...),
	}
}

// original returns the original rune range of the normalized runes [i, j).
func (n *normString) original(i, j int) span {
	if i >= j {
		if i > 0 && i <= len(n.align) {
			e := n.align[i-1].end
			return span{e, e}
		}
		return span{}
	}
	return span{n.align[i].start, n.align[j-1].end}
}

// change describes one rune of a transformation, as in tokenizers:
// delta 0 replaces the next old rune, delta > 0 inserts a rune, delta < 0
// replaces the next old rune and removes -delta further old runes.
type change struct {
	r     rune
	delta int
}

// transformRange replaces the runes [start, end) by the given changes.
// initialRemoved old runes at the start of the range are dropped before the
// first change is applied. This mirrors NormalizedString::transform_range,
// including how inserted runes inherit the alignment of the old rune before
// the current position.
func (n *normString) transformRange(start, end int, changes []change, initialRemoved int) {
	newRunes := make([]rune, 0, len(changes))
	newAlign := make([]span, 0, len(changes))
	old := start + initialRemoved // next old rune to consume
	for _, c := range changes {
		var a span
		if c.delta > 0 {
			if old >= 1 {
				a = n.align[old-1]
			}
		} else {
			a = n.align[old]
			old++
			if c.delta < 0 {
				old -= c.delta
			}
		}
		newRunes = append(newRunes, c.r)
		newAlign = append(newAlign, a)
	}
	n.runes = splice(n.runes, start, end, newRunes)
	n.align = splice(n.align, start, end, newAlign)
}

func splice[T any](s []T, i, j int, ins []T) []T {
	out := make([]T, 0, len(s)-(j-i)+len(ins))
	out = append(out, s[:i]...)
	out = append(out, ins...)
	return append(out, s[j:]...)
}

// replaceRange replaces the runes [start, end) by content. Like
// NormalizedString::replace, the old runes are removed first and the new
// ones are inserted, so they all take the alignment of the last old rune.
func (n *normString) replaceRange(start, end int, content []rune) {
	changes := make([]change, len(content))
	for i, r := range content {
		changes[i] = change{r, 1}
	}
	n.transformRange(start, end, changes, end-start)
}

// prepend inserts s before the first rune; both share the alignment of the
// old first rune. An empty string stays empty.
func (n *normString) prepend(s []rune) {
	if len(n.runes) == 0 || len(s) == 0 {
		return
	}
	changes := make([]change, 0, len(s)+1)
	for i, r := range s {
		d := 1
		if i == 0 {
			d = 0
		}
		changes = append(changes, change{r, d})
	}
	changes = append(changes, change{n.runes[0], 1})
	n.transformRange(0, 1, changes, 0)
}

// String returns the normalized text.
func (n *normString) String() string { return string(n.runes) }
