package unicodedata

import (
	"sort"
	"sync"
)

// decomposition is one entry of UnicodeData.txt field 5.
type decomposition struct {
	r      rune
	compat bool
	to     []rune
}

// Form is a Unicode normalization form.
type Form int

// The four normalization forms of UAX #15.
const (
	NFC Form = iota
	NFD
	NFKC
	NFKD
)

func (f Form) compat() bool  { return f == NFKC || f == NFKD }
func (f Form) compose() bool { return f == NFC || f == NFKC }

// CombiningClass returns the Canonical_Combining_Class of r.
func CombiningClass(r rune) uint8 { return lookup(cccTable, r) }

func findDecomposition(r rune) (decomposition, bool) {
	i := sort.Search(len(decompTable), func(i int) bool { return decompTable[i].r >= r })
	if i < len(decompTable) && decompTable[i].r == r {
		return decompTable[i], true
	}
	return decomposition{}, false
}

// Hangul syllable constants (Unicode chapter 3.12).
const (
	sBase  = 0xAC00
	lBase  = 0x1100
	vBase  = 0x1161
	tBase  = 0x11A7
	lCount = 19
	vCount = 21
	tCount = 28
	nCount = vCount * tCount
	sCount = lCount * nCount
)

func appendDecomposed(dst []rune, r rune, compat bool) []rune {
	if r >= sBase && r < sBase+sCount {
		s := r - sBase
		dst = append(dst, lBase+s/nCount, vBase+(s%nCount)/tCount)
		if t := s % tCount; t != 0 {
			dst = append(dst, tBase+t)
		}
		return dst
	}
	d, ok := findDecomposition(r)
	if !ok || (d.compat && !compat) {
		return append(dst, r)
	}
	for _, x := range d.to {
		dst = appendDecomposed(dst, x, compat)
	}
	return dst
}

var (
	composeOnce sync.Once
	composeMap  map[[2]rune]rune
)

func buildComposeMap() {
	composeMap = make(map[[2]rune]rune)
	for _, d := range decompTable {
		if d.compat || len(d.to) != 2 || lookup(compositionExclusionTable, d.r) == 1 {
			continue
		}
		composeMap[[2]rune{d.to[0], d.to[1]}] = d.r
	}
}

func compose(a, b rune) (rune, bool) {
	if a >= lBase && a < lBase+lCount && b >= vBase && b < vBase+vCount {
		return sBase + ((a-lBase)*vCount+(b-vBase))*tCount, true
	}
	if a >= sBase && a < sBase+sCount && (a-sBase)%tCount == 0 && b > tBase && b < tBase+tCount {
		return a + (b - tBase), true
	}
	composeOnce.Do(buildComposeMap)
	c, ok := composeMap[[2]rune{a, b}]
	return c, ok
}

// Normalize returns rs in the given normalization form.
func Normalize(f Form, rs []rune) []rune {
	out, _ := NormalizeWithChanges(f, rs)
	return out
}

// NormalizeWithChanges normalizes rs and also returns, for every output
// rune, how it relates to the input, in the convention of Hugging Face
// tokenizers' NormalizedString::transform: 0 means the rune replaces one
// input rune, +1 that it was inserted, and -k that it replaces one input
// rune and consumes k more.
//
// Decomposed runes after the first are inserted (+1); a composition of two
// runes adds their changes and consumes one (-1). Changes move with their
// runes during canonical reordering.
func NormalizeWithChanges(f Form, rs []rune) ([]rune, []int) {
	runes := make([]rune, 0, len(rs))
	deltas := make([]int, 0, len(rs))
	var tmp []rune
	for _, r := range rs {
		tmp = appendDecomposed(tmp[:0], r, f.compat())
		for i, x := range tmp {
			runes = append(runes, x)
			if i == 0 {
				deltas = append(deltas, 0)
			} else {
				deltas = append(deltas, 1)
			}
		}
	}
	reorder(runes, deltas)
	if !f.compose() {
		return runes, deltas
	}
	return recompose(runes, deltas)
}

// reorder sorts each run of non-starters by combining class (stable).
func reorder(rs []rune, ds []int) {
	for i := 0; i < len(rs); {
		if CombiningClass(rs[i]) == 0 {
			i++
			continue
		}
		j := i
		for j < len(rs) && CombiningClass(rs[j]) != 0 {
			j++
		}
		// Insertion sort keeps equal classes in order and is fast for the
		// short runs found in real text.
		for a := i + 1; a < j; a++ {
			for b := a; b > i && CombiningClass(rs[b-1]) > CombiningClass(rs[b]); b-- {
				rs[b-1], rs[b] = rs[b], rs[b-1]
				ds[b-1], ds[b] = ds[b], ds[b-1]
			}
		}
		i = j
	}
}

func recompose(rs []rune, ds []int) ([]rune, []int) {
	out := rs[:0]
	outD := ds[:0]
	starter := -1
	for i := range rs {
		r, d := rs[i], ds[i]
		cc := CombiningClass(r)
		if starter >= 0 {
			last := len(out) - 1
			blocked := false
			if last != starter {
				lc := CombiningClass(out[last])
				blocked = lc == 0 || lc >= cc
			}
			if !blocked {
				if c, ok := compose(out[starter], r); ok {
					out[starter] = c
					outD[starter] += d - 1
					continue
				}
			}
		}
		out = append(out, r)
		outD = append(outD, d)
		if cc == 0 {
			starter = len(out) - 1
		}
	}
	return out, outD
}
