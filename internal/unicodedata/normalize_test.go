package unicodedata

import (
	"bufio"
	"compress/gzip"
	"os"
	"strconv"
	"strings"
	"testing"
)

// TestNormalizationConformance runs the official UAX #15 test file
// (testdata/NormalizationTest.txt.gz): columns c1..c5 with
// c2 == NFC(c1..c3), c3 == NFD(c1..c3), c4 == NFKC(c1..c5),
// c5 == NFKD(c1..c5).
func TestNormalizationConformance(t *testing.T) {
	f, err := os.Open("testdata/NormalizationTest.txt.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(gz)
	n, failed := 0, 0
	for sc.Scan() {
		line := sc.Text()
		if line == "" || line[0] == '#' || line[0] == '@' {
			continue
		}
		cols := strings.Split(line, ";")
		if len(cols) < 5 {
			continue
		}
		c := make([]string, 5)
		for i := range 5 {
			c[i] = parseSeq(t, cols[i])
		}
		check := func(form Form, name string, inputs []int, want int) {
			for _, in := range inputs {
				got := string(Normalize(form, []rune(c[in])))
				if got != c[want] {
					failed++
					if failed <= 10 {
						t.Errorf("%s(c%d) of %q: got %+q, want %+q", name, in+1, line, got, c[want])
					}
				}
			}
		}
		check(NFC, "NFC", []int{0, 1, 2}, 1)
		check(NFC, "NFC", []int{3, 4}, 3)
		check(NFD, "NFD", []int{0, 1, 2}, 2)
		check(NFD, "NFD", []int{3, 4}, 4)
		check(NFKC, "NFKC", []int{0, 1, 2, 3, 4}, 3)
		check(NFKD, "NFKD", []int{0, 1, 2, 3, 4}, 4)
		n++
	}
	if n < 10000 {
		t.Fatalf("only %d test lines", n)
	}
	if failed > 0 {
		t.Errorf("%d checks failed", failed)
	}
}

func parseSeq(t *testing.T, s string) string {
	var b strings.Builder
	for _, f := range strings.Fields(s) {
		v, err := strconv.ParseUint(f, 16, 32)
		if err != nil {
			t.Fatalf("bad code point %q", f)
		}
		b.WriteRune(rune(v))
	}
	return b.String()
}

// The changes must account for every input rune, so that
// NormalizedString::transform consumes exactly the input.
func TestNormalizeChangesBalance(t *testing.T) {
	inputs := []string{
		"", "abc", "ä", "ä", "ﬁ", "한국어", "각",
		"ȩ́", "Ạ̊", "ẛ̣", "①②", "Straße",
	}
	for _, in := range inputs {
		for _, f := range []Form{NFC, NFD, NFKC, NFKD} {
			rs := []rune(in)
			out, ds := NormalizeWithChanges(f, rs)
			if len(out) != len(ds) {
				t.Fatalf("%q: %d runes, %d changes", in, len(out), len(ds))
			}
			consumed := 0
			for _, d := range ds {
				switch {
				case d > 0:
				case d <= 0:
					consumed += 1 - d
				}
			}
			if consumed != len(rs) {
				t.Errorf("form %d, %q -> %q: changes %v consume %d of %d runes", f, in, string(out), ds, consumed, len(rs))
			}
		}
	}
}
