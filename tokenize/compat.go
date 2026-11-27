package tokenize

import "sort"

// The character classes below come from Rust crates in tokenizers
// (unicode_categories, the Rust standard library), whose Unicode versions
// differ from Go's. compat_tables.go is derived from tokenizers itself, code
// point by code point (scripts/reference/generate.py compat), so the result
// does not depend on the Go release (ADR-004, ADR-011).

type runeRange struct{ lo, hi rune }

type lowerMapping struct {
	r  rune
	to string
}

func inTable(t []runeRange, r rune) bool {
	i := sort.Search(len(t), func(i int) bool { return t[i].hi >= r })
	return i < len(t) && t[i].lo <= r
}

// isRustWhitespace is char::is_whitespace (WhitespaceSplit, lstrip/rstrip).
func isRustWhitespace(r rune) bool { return inTable(rustWhitespaceTable, r) }

// isBertControl reports whether BertNormalizer's clean_text removes r.
func isBertControl(r rune) bool { return inTable(bertControlTable, r) }

// isBertWhitespace reports whether clean_text maps r to a space.
func isBertWhitespace(r rune) bool { return inTable(bertWhitespaceTable, r) }

// isBertPunct reports whether BertPreTokenizer isolates r.
func isBertPunct(r rune) bool { return inTable(bertPunctTable, r) }

// isMark reports whether StripAccents removes r.
func isMark(r rune) bool { return inTable(markTable, r) }

// toLower returns the Lowercase normalization of r (one or more runes).
func toLower(r rune) (string, bool) {
	i := sort.Search(len(lowercaseTable), func(i int) bool { return lowercaseTable[i].r >= r })
	if i < len(lowercaseTable) && lowercaseTable[i].r == r {
		return lowercaseTable[i].to, true
	}
	return "", false
}
