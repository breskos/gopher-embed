package tokenize

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
)

// TOK-030: IDs, tokens and offsets match the Python tokenizers library
// exactly for every case of the German corpus.
func TestReferenceCandidateModels(t *testing.T) {
	for _, m := range testcorpus.CandidateModels {
		t.Run(m.Slug, func(t *testing.T) {
			path := m.File("tokenizer.json")
			if path == "" {
				testcorpus.SkipOrFail(t, "tokenizer.json of %s@%s not in the Hugging Face cache", m.Repo, m.Revision)
			}
			tok, err := Load(path)
			if err != nil {
				t.Fatal(err)
			}
			compareReference(t, tok, m.Slug)
		})
	}
}

func compareReference(t *testing.T, tok *Tokenizer, slug string) {
	t.Helper()
	compareCorpus(t, tok, slug)
	comparePairs(t, tok.WithTruncation(nil), slug)
}

// compareCorpus checks every corpus case against the reference.
func compareCorpus(t *testing.T, tok *Tokenizer, slug string) {
	t.Helper()
	// The Python reference runs without truncation.
	tok = tok.WithTruncation(nil)
	cases, err := testcorpus.Corpus()
	if err != nil {
		t.Fatal(err)
	}
	_, rows, err := testcorpus.TokenizeReference(slug)
	if err != nil {
		t.Fatal(err)
	}
	failed := 0
	for i, c := range cases {
		b, _ := c.Bytes()
		got := tok.Encode(string(b))
		want := rows[i]
		if diff := diffEncoding(got, want); diff != "" {
			failed++
			if failed <= 8 {
				t.Errorf("%s (%s): %s", c.ID, c.Category, diff)
			}
		}
		// TOK-025
		if dec := tok.Decode(got.IDs, true); dec != want.Decoded {
			failed++
			if failed <= 8 {
				t.Errorf("%s: Decode = %q, want %q", c.ID, dec, want.Decoded)
			}
		}
		// TOK-024: Count equals the encoding without special tokens.
		special := 0
		for _, s := range got.SpecialTokensMask {
			special += s
		}
		if n := tok.Count(string(b)); n != got.Len()-special {
			failed++
			if failed <= 8 {
				t.Errorf("%s: Count = %d, want %d", c.ID, n, got.Len()-special)
			}
		}
	}
	if failed > 0 {
		t.Errorf("%d of %d cases differ", failed, len(cases))
	}
}

// comparePairs checks pairs, truncation strategies and batch padding
// (TOK-021 – TOK-023) against the ".pairs" reference.
func comparePairs(t *testing.T, tok *Tokenizer, slug string) {
	t.Helper()
	_, rows, err := testcorpus.TokenizeReference(slug + ".pairs")
	if err != nil {
		t.Fatal(err)
	}
	triples, err := testcorpus.Similarity()
	if err != nil {
		t.Fatal(err)
	}
	byID := map[string]testcorpus.TokenizeRow{}
	for _, r := range rows {
		byID[r.ID] = r
	}
	check := func(id string, got Encoding, err error) {
		t.Helper()
		want, ok := byID[id]
		if !ok {
			t.Fatalf("reference %s missing", id)
		}
		if want.Error != "" {
			if !errors.Is(err, ErrTruncation) {
				t.Errorf("%s: err = %v, want ErrTruncation (%s)", id, err, want.Error)
			}
			return
		}
		if err != nil {
			t.Errorf("%s: %v", id, err)
			return
		}
		if diff := diffEncoding(got, want); diff != "" {
			t.Errorf("%s: %s", id, diff)
		}
		for i, m := range want.AttentionMask {
			if got.AttentionMask[i] != m {
				t.Errorf("%s: attention mask %v, want %v", id, got.AttentionMask, want.AttentionMask)
				break
			}
		}
	}
	for _, tr := range triples {
		e, err := tok.EncodePair(tr.Query, tr.Similar)
		check(tr.ID+"/pair", e, err)
		for _, c := range []struct {
			n    int
			s    TruncationStrategy
			name string
		}{{12, LongestFirst, "longest_first"}, {7, LongestFirst, "longest_first"}, {14, OnlySecond, "only_second"}} {
			e, err := tok.WithTruncation(&Truncation{MaxLength: c.n, Strategy: c.s}).EncodePair(tr.Query, tr.Similar)
			check(fmt.Sprintf("%s/pair/%s/%d", tr.ID, c.name, c.n), e, err)
		}
		e = tok.WithTruncation(&Truncation{MaxLength: 8}).Encode(tr.Query)
		check(tr.ID+"/single/8", e, nil)
		if !e.Truncated && e.Len() == 8 && tok.Count(tr.Query) > 6 {
			t.Errorf("%s: Truncated not set", tr.ID)
		}
	}

	cases, _ := testcorpus.Corpus()
	var texts []string
	for _, c := range cases[:6] {
		b, _ := c.Bytes()
		texts = append(texts, string(b))
	}
	var pad Padding
	for _, cand := range []string{"<pad>", "[PAD]", "<|endoftext|>"} {
		if id, ok := tok.TokenToID(cand); ok {
			pad = Padding{ID: id, Token: cand}
			break
		}
	}
	for i, e := range tok.WithPadding(&pad).EncodeBatch(texts) {
		check(fmt.Sprintf("batch/%d", i), e, nil)
	}
}

func diffEncoding(got Encoding, want testcorpus.TokenizeRow) string {
	n := max(len(got.IDs), len(want.IDs))
	for i := range n {
		if i >= len(got.IDs) || i >= len(want.IDs) {
			return fmt.Sprintf("length %d, want %d; got tail %q, want tail %q", len(got.IDs), len(want.IDs), tail(got.Tokens, i), tail(want.Tokens, i))
		}
		o := got.Offsets[i]
		w := want.Offsets[i]
		if got.IDs[i] != want.IDs[i] || got.Tokens[i] != want.Tokens[i] || o.Start != w[0] || o.End != w[1] || got.TypeIDs[i] != want.TypeIDs[i] {
			return fmt.Sprintf("token %d: got %q id=%d off=%v, want %q id=%d off=%v (context got %q want %q)",
				i, got.Tokens[i], got.IDs[i], o, want.Tokens[i], want.IDs[i], w, window(got.Tokens, i), window(want.Tokens, i))
		}
	}
	return ""
}

func tail(s []string, i int) string {
	if i >= len(s) {
		return ""
	}
	return strings.Join(s[i:min(len(s), i+5)], " ")
}

func window(s []string, i int) string {
	return strings.Join(s[max(0, i-2):min(len(s), i+3)], " ")
}

// TOK-030 for the tiny test tokenizers in testdata/tinymodel (no download).
func TestReferenceTiny(t *testing.T) {
	for _, name := range []string{"wordpiece", "unigram"} {
		t.Run(name, func(t *testing.T) {
			tok, err := Load(testcorpus.TinyModelDir() + "/" + name + "/tokenizer.json")
			if err != nil {
				t.Fatal(err)
			}
			compareReference(t, tok, "tiny-"+name)
		})
	}
}

// TOK-011, TOK-012, TOK-015: every supported component, combined in
// synthetic tokenizers, matches tokenizers on the whole corpus.
func TestReferenceComponents(t *testing.T) {
	dir := testcorpus.ReferenceDir() + "/tokenize/components/"
	cases, err := testcorpus.Corpus()
	if err != nil {
		t.Fatal(err)
	}
	texts := map[string]string{}
	for _, c := range cases {
		b, _ := c.Bytes()
		texts[c.ID] = string(b)
	}
	for _, name := range []string{"bert-lowercase", "nfd-strip-lower", "nfc-prepend-first", "nfkd-replace", "roberta-added",
		"bpe-gpt2", "bpe-roberta", "bpe-suffix", "bpe-fallback"} {
		t.Run(name, func(t *testing.T) {
			tok, err := Load(dir + name + ".tokenizer.json")
			if err != nil {
				t.Fatal(err)
			}
			_, rows, err := testcorpus.TokenizeReference("components/" + name)
			if err != nil {
				t.Fatal(err)
			}
			failed := 0
			for _, r := range rows {
				var got Encoding
				switch {
				case r.ID == "pair":
					got, err = tok.EncodePair(r.Text, "Im Café Krone.")
					if err != nil {
						t.Fatal(err)
					}
				case r.Text != "":
					got = tok.Encode(r.Text)
				default:
					got = tok.Encode(texts[r.ID])
				}
				if diff := diffEncoding(got, r); diff != "" {
					failed++
					if failed <= 6 {
						t.Errorf("%s: %s", r.ID, diff)
					}
					continue
				}
				if r.ID != "pair" {
					if dec := tok.Decode(got.IDs, true); dec != r.Decoded {
						failed++
						if failed <= 6 {
							t.Errorf("%s: Decode = %q, want %q", r.ID, dec, r.Decoded)
						}
					}
				}
			}
			if failed > 0 {
				t.Errorf("%d of %d rows differ", failed, len(rows))
			}
		})
	}
}

// TOK-002: tokenizers built from vocab.txt and sentencepiece.bpe.model
// match what transformers builds from the same files.
func TestReferenceLoaders(t *testing.T) {
	dir := testcorpus.TinyModelDir()
	t.Run("vocab", func(t *testing.T) {
		tok, err := LoadDir(dir + "/vocab")
		if err != nil {
			t.Fatal(err)
		}
		compareReference(t, tok, "tiny-vocab")
	})
	t.Run("vocab-lower", func(t *testing.T) {
		data, err := os.ReadFile(dir + "/vocab/vocab.txt")
		if err != nil {
			t.Fatal(err)
		}
		tok, err := FromVocab(data, DefaultVocabOptions())
		if err != nil {
			t.Fatal(err)
		}
		compareCorpus(t, tok, "tiny-vocab-lower")
	})
	t.Run("spm", func(t *testing.T) {
		tok, err := LoadDir(dir + "/spm")
		if err != nil {
			t.Fatal(err)
		}
		compareReference(t, tok, "tiny-spm")
	})
	t.Run("e5-spm", func(t *testing.T) {
		m := testcorpus.CandidateModels[0]
		path := m.File(SentencePiece)
		if path == "" {
			testcorpus.SkipOrFail(t, "%s of %s@%s not in the Hugging Face cache", SentencePiece, m.Repo, m.Revision)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		tok, err := FromSentencePiece(data)
		if err != nil {
			t.Fatal(err)
		}
		compareReference(t, tok, m.Slug+".spm")
	})
}

// TOK-014: GPT-2's byte-level BPE matches tokenizers.
func TestReferenceGPT2(t *testing.T) {
	m := testcorpus.GPT2
	path := m.File(TokenizerJSON)
	if path == "" {
		testcorpus.SkipOrFail(t, "tokenizer.json of %s@%s not in the Hugging Face cache", m.Repo, m.Revision)
	}
	tok, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	compareReference(t, tok, m.Slug)
}
