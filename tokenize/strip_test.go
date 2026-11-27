package tokenize

import "testing"

func TestTrimSpacePython(t *testing.T) {
	// The full list of str.isspace() characters of CPython 3.9.
	ws := []rune{0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680,
		0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
		0x2028, 0x2029, 0x202f, 0x205f, 0x3000}
	set := map[rune]bool{}
	for _, r := range ws {
		set[r] = true
	}
	for r := rune(0); r < 0x3100; r++ {
		if isPythonSpace(r) != set[r] {
			t.Errorf("isPythonSpace(%#x) = %v", r, !set[r])
		}
	}
	if got := TrimSpacePython("\x1c  Lea \u200b\u3000"); got != "Lea \u200b" {
		t.Errorf("got %q", got)
	}
}
