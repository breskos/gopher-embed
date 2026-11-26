package testcorpus

import (
	"os"
	"strings"
	"testing"
	"unicode/utf8"
)

// TOK-031: the corpus covers every required category.
func TestCorpusCoverage(t *testing.T) {
	cases, err := Corpus()
	if err != nil {
		t.Fatal(err)
	}
	required := []string{
		"alltag", "umlaute", "grossschreibung", "komposita", "abkuerzungen",
		"zahlen", "geld", "telefon", "uhrzeit", "emoji", "gemischt",
		"tippfehler", "leerzeichen", "leer", "lang", "ungueltiges_utf8",
	}
	seen := map[string]bool{}
	ids := map[string]bool{}
	for _, c := range cases {
		if ids[c.ID] {
			t.Errorf("duplicate id %s", c.ID)
		}
		ids[c.ID] = true
		seen[c.Category] = true
		if c.Text != "" && c.Hex != "" {
			t.Errorf("%s: both text and hex set", c.ID)
		}
		b, err := c.Bytes()
		if err != nil {
			t.Error(err)
			continue
		}
		switch c.Category {
		case "ungueltiges_utf8":
			if utf8.Valid(b) {
				t.Errorf("%s: expected invalid UTF-8", c.ID)
			}
		case "lang":
			if len(b) < 2000 {
				t.Errorf("%s: only %d bytes, want a very long text", c.ID, len(b))
			}
		}
	}
	for _, cat := range required {
		if !seen[cat] {
			t.Errorf("category %q missing", cat)
		}
	}
	if !strings.Contains(string(mustBytes(t, cases, "komposita-01")), "Donaudampfschifffahrtsgesellschaft") {
		t.Error("komposita-01 changed")
	}
}

func mustBytes(t *testing.T, cases []Case, id string) []byte {
	t.Helper()
	for _, c := range cases {
		if c.ID == id {
			b, err := c.Bytes()
			if err != nil {
				t.Fatal(err)
			}
			return b
		}
	}
	t.Fatalf("case %s not found", id)
	return nil
}

func TestBytesErrors(t *testing.T) {
	if _, err := (Case{ID: "x", Hex: "zz"}).Bytes(); err == nil {
		t.Error("invalid hex accepted")
	}
}

// ENC-053
func TestSimilarity(t *testing.T) {
	triples, err := Similarity()
	if err != nil {
		t.Fatal(err)
	}
	if len(triples) < 10 {
		t.Errorf("only %d triples", len(triples))
	}
	for _, tr := range triples {
		if tr.Query == "" || tr.Similar == "" || tr.Dissimilar == "" {
			t.Errorf("%s: empty field", tr.ID)
		}
	}
}

func TestReadJSONLErrors(t *testing.T) {
	if _, err := readJSONL[Case]("does-not-exist.jsonl"); err == nil {
		t.Error("missing file accepted")
	}
	dir := t.TempDir() + "/bad.jsonl"
	writeFile(t, dir, "{\"id\":\"a\",\"unknown\":1}\n")
	if _, err := readJSONL[Case](dir); err == nil {
		t.Error("unknown field accepted")
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}
