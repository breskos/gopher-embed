// Package unicodedata holds Unicode tables generated from a fixed version of
// the Unicode Character Database and the algorithms built on them. The
// version is pinned to match the Rust crates used by the Hugging Face
// tokenizers reference (docs/adr/004-unicode.md); Go's own unicode package
// may follow a different version.
package unicodedata

// propRange maps the code points lo..hi (inclusive) to a property value.
type propRange struct {
	lo, hi uint32
	val    uint8
}

func lookup(table []propRange, r rune) uint8 {
	c := uint32(r)
	lo, hi := 0, len(table)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		switch {
		case c < table[m].lo:
			hi = m
		case c > table[m].hi:
			lo = m + 1
		default:
			return table[m].val
		}
	}
	return 0
}

// Grapheme_Cluster_Break values.
const (
	gcbOther uint8 = iota
	gcbCR
	gcbLF
	gcbControl
	gcbExtend
	gcbZWJ
	gcbRegional_Indicator
	gcbPrepend
	gcbSpacingMark
	gcbL
	gcbV
	gcbT
	gcbLV
	gcbLVT
)

// Indic_Conjunct_Break values.
const (
	incbNone uint8 = iota
	incbConsonant
	incbExtend
	incbLinker
)

// NextGraphemeBoundary returns the end index of the extended grapheme
// cluster that starts at rs[start], following the rules of UAX #29 for the
// generated Unicode version. It returns start if start >= len(rs).
func NextGraphemeBoundary(rs []rune, start int) int {
	if start >= len(rs) {
		return start
	}
	prev := lookup(gcbTable, rs[start])
	// State for GB11: inside "ExtPict Extend*" (and whether a ZWJ followed).
	emoji := lookup(extPictTable, rs[start]) == 1
	emojiZWJ := false
	// State for GB12/13: number of regional indicators in the current run.
	ri := 0
	if prev == gcbRegional_Indicator {
		ri = 1
	}
	// State for GB9c: "Consonant [Extend Linker]*" seen, and whether a
	// Linker occurred in that tail.
	incb := lookup(incbTable, rs[start])
	conjunct := incb == incbConsonant
	linker := false

	i := start + 1
	for ; i < len(rs); i++ {
		r := rs[i]
		cur := lookup(gcbTable, r)
		curIncb := lookup(incbTable, r)
		curPict := lookup(extPictTable, r) == 1
		if !joins(prev, cur, emojiZWJ && curPict, ri, conjunct && linker && curIncb == incbConsonant) {
			break
		}

		// Update GB11 state.
		switch {
		case curPict:
			emoji, emojiZWJ = true, false
		case emoji && cur == gcbExtend:
			// stays in ExtPict Extend*
		case emoji && cur == gcbZWJ && !emojiZWJ:
			emojiZWJ = true
		default:
			emoji, emojiZWJ = false, false
		}
		// Update GB12/13 state.
		if cur == gcbRegional_Indicator {
			ri++
		} else {
			ri = 0
		}
		// Update GB9c state.
		switch {
		case curIncb == incbConsonant:
			conjunct, linker = true, false
		case conjunct && curIncb == incbLinker:
			linker = true
		case conjunct && curIncb == incbExtend:
		default:
			conjunct, linker = false, false
		}
		prev = cur
	}
	return i
}

// joins reports whether there is no boundary between two code points with
// the break properties prev and cur (UAX #29, rules GB3 – GB999).
func joins(prev, cur uint8, afterEmojiZWJ bool, ri int, afterConjunctLinker bool) bool {
	switch {
	case prev == gcbCR && cur == gcbLF: // GB3
		return true
	case prev == gcbControl || prev == gcbCR || prev == gcbLF: // GB4
		return false
	case cur == gcbControl || cur == gcbCR || cur == gcbLF: // GB5
		return false
	case prev == gcbL && (cur == gcbL || cur == gcbV || cur == gcbLV || cur == gcbLVT): // GB6
		return true
	case (prev == gcbLV || prev == gcbV) && (cur == gcbV || cur == gcbT): // GB7
		return true
	case (prev == gcbLVT || prev == gcbT) && cur == gcbT: // GB8
		return true
	case cur == gcbExtend || cur == gcbZWJ: // GB9
		return true
	case cur == gcbSpacingMark: // GB9a
		return true
	case prev == gcbPrepend: // GB9b
		return true
	case afterConjunctLinker: // GB9c
		return true
	case prev == gcbZWJ && afterEmojiZWJ: // GB11
		return true
	case prev == gcbRegional_Indicator && cur == gcbRegional_Indicator: // GB12, GB13
		return ri%2 == 1
	}
	return false // GB999
}
