package unicodedata

import (
	"bufio"
	"os"
	"strconv"
	"strings"
	"testing"
)

// TestGraphemeBreakConformance runs the official UAX #29 test cases of the
// generated Unicode version (testdata/GraphemeBreakTest.txt).
func TestGraphemeBreakConformance(t *testing.T) {
	f, err := os.Open("testdata/GraphemeBreakTest.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	n := 0
	for sc.Scan() {
		line := sc.Text()
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var rs []rune
		var want []int // boundaries after the leading one
		for _, field := range strings.Fields(line) {
			switch field {
			case "÷":
				if len(rs) > 0 {
					want = append(want, len(rs))
				}
			case "×":
			default:
				v, err := strconv.ParseUint(field, 16, 32)
				if err != nil {
					t.Fatalf("bad line %q", line)
				}
				rs = append(rs, rune(v))
			}
		}
		var got []int
		for i := 0; i < len(rs); {
			i = NextGraphemeBoundary(rs, i)
			got = append(got, i)
		}
		if !equal(got, want) {
			t.Errorf("%s: boundaries %v, want %v", line, got, want)
		}
		n++
	}
	if n < 500 {
		t.Fatalf("only %d test lines", n)
	}
}

func equal(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestNextGraphemeBoundaryEnd(t *testing.T) {
	if got := NextGraphemeBoundary(nil, 0); got != 0 {
		t.Errorf("got %d", got)
	}
	if got := NextGraphemeBoundary([]rune("ab"), 5); got != 5 {
		t.Errorf("got %d", got)
	}
}

func BenchmarkGraphemes(b *testing.B) {
	rs := []rune("Lea trinkt Kaffee im Café Krone 👨‍👩‍👧‍👦 🇩🇪 ä")
	for b.Loop() {
		for i := 0; i < len(rs); {
			i = NextGraphemeBoundary(rs, i)
		}
	}
}
