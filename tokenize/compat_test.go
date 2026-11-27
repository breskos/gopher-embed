package tokenize

import "testing"

// Spot checks of the tables derived from tokenizers (compat_tables.go).
func TestCompatTables(t *testing.T) {
	if compatVersion == "" {
		t.Error("no version")
	}
	for r, want := range map[rune]bool{'\t': false, 0: true, 0xFFFD: true, 0x200B: true, 'a': false, 0xD7FF: false, 0xE000: true} {
		if got := isBertControl(r); got != want {
			t.Errorf("isBertControl(%#x) = %v", r, got)
		}
	}
	for r, want := range map[rune]bool{' ': true, '\n': true, 0x3000: true, 0x200B: false, 'x': false} {
		if got := isRustWhitespace(r); got != want {
			t.Errorf("isRustWhitespace(%#x) = %v", r, got)
		}
	}
	for r, want := range map[rune]bool{'$': true, '.': true, '„': true, 'a': false, ' ': false} {
		if got := isBertPunct(r); got != want {
			t.Errorf("isBertPunct(%q) = %v", r, got)
		}
	}
	if !isMark(0x0308) || isMark('a') {
		t.Error("isMark")
	}
	if !isBertWhitespace('\t') || isBertWhitespace('a') {
		t.Error("isBertWhitespace")
	}
	for r, want := range map[rune]string{'A': "a", 'Ä': "ä", 0x130: "i̇", 'ẞ': "ß"} {
		if got, ok := toLower(r); !ok || got != want {
			t.Errorf("toLower(%q) = %q, %v", r, got, ok)
		}
	}
	if _, ok := toLower('a'); ok {
		t.Error("toLower('a') listed")
	}
}
