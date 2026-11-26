package testcorpus

import (
	"math"
	"path/filepath"
	"testing"
	"unicode/utf8"

	"github.com/breskos/gopher-embed/vec"
)

func corpusIDs(t *testing.T) []string {
	t.Helper()
	cases, err := Corpus()
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, len(cases))
	for i, c := range cases {
		ids[i] = c.ID
	}
	return ids
}

// ADR-006: every tokenizer reference covers the whole corpus in order, and
// its offsets fit the texts.
func TestTokenizeReferences(t *testing.T) {
	cases, err := Corpus()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"multilingual-e5-small",
		"paraphrase-multilingual-minilm-l12-v2",
		"tiny-wordpiece",
		"tiny-unigram",
	} {
		t.Run(name, func(t *testing.T) {
			meta, rows, err := TokenizeReference(name)
			if err != nil {
				t.Fatal(err)
			}
			if meta.OffsetUnit != "codepoint" || meta.Versions["tokenizers"] == "" {
				t.Errorf("meta = %+v", meta)
			}
			if len(rows) != len(cases) {
				t.Fatalf("%d rows, corpus has %d cases", len(rows), len(cases))
			}
			for i, r := range rows {
				if r.ID != cases[i].ID {
					t.Fatalf("row %d: id %s, want %s", i, r.ID, cases[i].ID)
				}
				n := len(r.IDs)
				if len(r.Tokens) != n || len(r.TypeIDs) != n || len(r.AttentionMask) != n || len(r.Offsets) != n {
					t.Fatalf("%s: field lengths differ", r.ID)
				}
				b, _ := cases[i].Bytes()
				runes := utf8.RuneCount(b) // invalid bytes count as one U+FFFD each
				for _, o := range r.Offsets {
					if o[0] < 0 || o[0] > o[1] || o[1] > runes {
						t.Fatalf("%s: offset %v outside text of %d runes", r.ID, o, runes)
					}
				}
			}
		})
	}
}

func TestTokenizeReferenceMissing(t *testing.T) {
	if _, _, err := TokenizeReference("does-not-exist"); err == nil {
		t.Error("missing reference accepted")
	}
}

// ADR-006, ENC-022: embedding references are complete, finite, and
// normalized exactly when the model has a Normalize module.
func TestEmbedReferences(t *testing.T) {
	ids := corpusIDs(t)
	for _, c := range []struct {
		dir        string
		dim        int
		normalized bool
	}{
		{filepath.Join(ReferenceDir(), "embed", "multilingual-e5-small"), 384, true},
		{filepath.Join(ReferenceDir(), "embed", "paraphrase-multilingual-minilm-l12-v2"), 384, false},
		{filepath.Join(TinyModelDir(), "wordpiece", "reference"), 32, false},
	} {
		t.Run(filepath.Base(filepath.Dir(c.dir))+"/"+filepath.Base(c.dir), func(t *testing.T) {
			meta, vecs, err := EmbedReference(c.dir)
			if err != nil {
				t.Fatal(err)
			}
			if meta.Dim != c.dim || len(vecs) != len(ids) {
				t.Fatalf("dim %d, %d vectors; want %d, %d", meta.Dim, len(vecs), c.dim, len(ids))
			}
			for i, id := range meta.IDs {
				if id != ids[i] {
					t.Fatalf("id %d = %s, want %s", i, id, ids[i])
				}
			}
			allUnit := true
			for i, v := range vecs {
				for _, x := range v {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("vector %d not finite", i)
					}
				}
				if math.Abs(float64(vec.Norm(v))-1) > 1e-5 {
					allUnit = false
				}
			}
			if allUnit != c.normalized {
				t.Errorf("normalized = %v, want %v", allUnit, c.normalized)
			}
		})
	}
	if _, _, err := EmbedReference(t.TempDir()); err == nil {
		t.Error("empty directory accepted")
	}
}
