package tokenize

import (
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
)

func tinyPath(name string) string {
	return testcorpus.TinyModelDir() + "/" + name + "/tokenizer.json"
}

func loadTiny(t testing.TB, name string) *Tokenizer {
	t.Helper()
	tok, err := Load(tinyPath(name))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// TOK-032: invalid UTF-8 is replaced like Python's decode(errors="replace").
// Expected rune counts were produced with CPython 3.9.
func TestDecodeTextLikePython(t *testing.T) {
	cases := map[string]int{
		"c3": 1, "e282": 1, "e28241": 2, "f09f98": 1, "f09f9841": 2, "eda080": 3,
		"eda0": 2, "f4908080": 4, "c0af": 2, "80": 1, "fe": 1, "e0809f": 3,
		"f0808080": 4, "41ff42": 3, "e2": 1, "f09f": 1, "": 0, "c3a4": 1,
	}
	for h, want := range cases {
		b, _ := hex.DecodeString(h)
		rs, off := decodeText(string(b))
		if len(rs) != want {
			t.Errorf("%s: %d runes, want %d", h, len(rs), want)
		}
		if len(off) != len(rs)+1 || off[len(rs)] != len(b) {
			t.Errorf("%s: byte offsets %v", h, off)
		}
	}
}

// TOK-020: byte offsets point at the same text as rune offsets.
func TestByteOffsets(t *testing.T) {
	tok := loadTiny(t, "unigram")
	text := "Über die Brücke läuft ein Bär 😊."
	e := tok.Encode(text)
	rs := []rune(text)
	for i := range e.IDs {
		o, b := e.Offsets[i], e.ByteOffsets[i]
		if e.SpecialTokensMask[i] == 1 {
			continue
		}
		if string(rs[o.Start:o.End]) != text[b.Start:b.End] {
			t.Errorf("token %d: runes %q, bytes %q", i, string(rs[o.Start:o.End]), text[b.Start:b.End])
		}
	}
}

// TOK-001: unsupported components fail with their name; broken files fail
// with ErrCorrupt. Nothing is silently ignored.
func TestFromJSONErrors(t *testing.T) {
	base, err := os.ReadFile(tinyPath("unigram"))
	if err != nil {
		t.Fatal(err)
	}
	replace := func(old, new string) string {
		s := strings.Replace(string(base), old, new, 1)
		if s == string(base) {
			t.Fatalf("replace %q: not found", old)
		}
		return s
	}
	cases := []struct {
		name, json string
		want       error
		mention    string
	}{
		{"not json", "{", ErrCorrupt, ""},
		{"no model", `{"model": null}`, ErrCorrupt, ""},
		{"WordLevel model", `{"model": {"type": "WordLevel"}}`, ErrUnsupported, "WordLevel"},
		{"BPE dropout", `{"model": {"type": "BPE", "dropout": 0.1, "vocab": {}, "merges": []}}`, ErrUnsupported, "dropout"},
		{"BPE merge", `{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": ["a b"]}}`, ErrCorrupt, ""},
		{"BPE merge result", `{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": [["a", "a"]]}}`, ErrCorrupt, ""},
		{"BPE unk", `{"model": {"type": "BPE", "unk_token": "x", "vocab": {"a": 0}, "merges": []}}`, ErrCorrupt, ""},
		{"BPE ids", `{"model": {"type": "BPE", "vocab": {"a": 1}, "merges": []}}`, ErrCorrupt, ""},
		{"BPE merge form", `{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": [1]}}`, ErrCorrupt, ""},
		{"untyped", `{"model": {}}`, ErrCorrupt, ""},
		{"normalizer", replace(`"type": "NFKC"`, `"type": "Nmt"`), ErrUnsupported, "Nmt"},
		{"pre-tokenizer", replace(`"type": "Metaspace"`, `"type": "Digits"`), ErrUnsupported, "Digits"},
		{"post-processor", replace(`"type": "TemplateProcessing"`, `"type": "Sequence"`), ErrUnsupported, "Sequence"},
		{"prepend scheme", replace(`"prepend_scheme": "always"`, `"prepend_scheme": "sometimes"`), ErrUnsupported, "sometimes"},
		{"byte fallback", replace(`"byte_fallback": false`, `"byte_fallback": true`), ErrUnsupported, "byte_fallback"},
		{"unk id", replace(`"unk_id": 3`, `"unk_id": 99999`), ErrCorrupt, ""},
		{"regex", `{"normalizer": {"type": "Replace", "pattern": {"Regex": "(?<=a)b"}, "content": ""}, "model": {"type": "Unigram"}}`, ErrUnsupported, "regex"},
		{"empty pattern", `{"normalizer": {"type": "Replace", "pattern": {}, "content": ""}, "model": {"type": "Unigram"}}`, ErrCorrupt, ""},
		{"charsmap", `{"normalizer": {"type": "Precompiled", "precompiled_charsmap": "AAAA"}, "model": {"type": "Unigram"}}`, ErrCorrupt, ""},
		{"truncation stride", replace(`"truncation": null`, `"truncation": {"max_length": 5, "strategy": "LongestFirst", "stride": 2, "direction": "Right"}`), ErrUnsupported, "stride"},
		{"padding fixed", replace(`"padding": null`, `"padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_id": 1, "pad_type_id": 0, "pad_token": "<pad>"}`), ErrUnsupported, "Fixed"},
		{"decoder", replace("\"decoder\": {\n    \"type\": \"Metaspace\"", `"decoder": {"type": "ByteFallback"`), ErrUnsupported, "ByteFallback"},
		{"template token", replace(`"id": "<s>"`, `"id": "<x>"`), ErrCorrupt, ""},
		{"added single word", replace(`"added_tokens": []`, `"added_tokens": [{"id": 5, "content": "x", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": true}]`), ErrUnsupported, "single_word"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := FromJSON([]byte(c.json))
			if !errors.Is(err, c.want) {
				t.Fatalf("err = %v, want %v", err, c.want)
			}
			if c.mention != "" && !strings.Contains(err.Error(), c.mention) {
				t.Errorf("error %q does not name %q", err, c.mention)
			}
		})
	}
	if _, err := Load("does-not-exist.json"); err == nil {
		t.Error("Load of missing file succeeded")
	}
}

func TestTruncationFromFile(t *testing.T) {
	data, err := os.ReadFile(tinyPath("unigram"))
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Replace(string(data), `"truncation": null`, `"truncation": {"max_length": 5, "strategy": "OnlyFirst", "stride": 0, "direction": "Right"}`, 1)
	s = strings.Replace(s, `"padding": null`, `"padding": {"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": 4, "pad_id": 1, "pad_type_id": 0, "pad_token": "<pad>"}`, 1)
	tok, err := FromJSON([]byte(s))
	if err != nil {
		t.Fatal(err)
	}
	if tr := tok.Truncation(); tr == nil || tr.MaxLength != 5 || tr.Strategy != OnlyFirst {
		t.Errorf("Truncation = %+v", tr)
	}
	if p := tok.Padding(); p == nil || p.ID != 1 || p.MultipleOf != 4 {
		t.Errorf("Padding = %+v", p)
	}
	e := tok.Encode("Lea trinkt Kaffee im Café Krone.")
	if e.Len() != 5 || !e.Truncated || e.IDs[4] != 2 {
		t.Errorf("Encode = %v (truncated %v), want 5 tokens ending in </s>", e.Tokens, e.Truncated)
	}
	batch := tok.EncodeBatch([]string{"Lea", "Lea trinkt"})
	// "Lea trinkt" is truncated to 5 tokens; 5 rounded up to a multiple of 4.
	if batch[0].Len() != 8 || batch[1].Len() != 8 || batch[0].AttentionMask[7] != 0 {
		t.Errorf("padded lengths %d, %d, want 8", batch[0].Len(), batch[1].Len())
	}
	if tok.WithTruncation(nil).Truncation() != nil || tok.WithPadding(nil).Padding() != nil {
		t.Error("With…(nil) did not disable")
	}
	if tok.Truncation() == nil {
		t.Error("WithTruncation changed the original tokenizer")
	}
}

func TestAccessors(t *testing.T) {
	for _, name := range []string{"unigram", "wordpiece"} {
		tok := loadTiny(t, name)
		if tok.VocabSize() < 100 {
			t.Errorf("%s: VocabSize = %d", name, tok.VocabSize())
		}
		for _, s := range []string{"Lea", "▁Lea"} {
			if id, ok := tok.TokenToID(s); ok {
				if back, ok := tok.IDToToken(id); !ok || back != s {
					t.Errorf("%s: IDToToken(%d) = %q", name, id, back)
				}
			}
		}
		if _, ok := tok.IDToToken(-1); ok {
			t.Errorf("%s: IDToToken(-1) ok", name)
		}
		if _, ok := tok.IDToToken(1 << 30); ok {
			t.Errorf("%s: IDToToken(huge) ok", name)
		}
		if _, ok := tok.TokenToID("no such token at all"); ok {
			t.Errorf("%s: TokenToID(unknown) ok", name)
		}
	}
	wp := loadTiny(t, "wordpiece")
	if id, ok := wp.TokenToID("[CLS]"); !ok || id != 2 {
		t.Errorf("TokenToID([CLS]) = %d, %v", id, ok)
	}
}

// WordPiece: words longer than max_input_chars_per_word become [UNK].
func TestWordPieceLongWord(t *testing.T) {
	tok := loadTiny(t, "wordpiece")
	e := tok.Encode(strings.Repeat("a", 101))
	if e.Len() != 3 || e.Tokens[1] != "[UNK]" {
		t.Errorf("tokens %v", e.Tokens)
	}
}

func TestEmptyText(t *testing.T) {
	for _, name := range []string{"unigram", "wordpiece"} {
		tok := loadTiny(t, name)
		e := tok.Encode("")
		if e.Len() != 2 {
			t.Errorf("%s: %v", name, e.Tokens)
		}
		if tok.Count("") != 0 {
			t.Errorf("%s: Count of empty text", name)
		}
	}
}

// TOK-041: a tokenizer is safe for concurrent use and gives the same result
// in every goroutine.
func TestConcurrentEncode(t *testing.T) {
	tok := loadTiny(t, "unigram")
	cases, err := testcorpus.Corpus()
	if err != nil {
		t.Fatal(err)
	}
	want := make([]Encoding, len(cases))
	texts := make([]string, len(cases))
	for i, c := range cases {
		b, _ := c.Bytes()
		texts[i] = string(b)
		want[i] = tok.Encode(texts[i])
	}
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for k := range texts {
				i := (k + g) % len(texts)
				got := tok.Encode(texts[i])
				if len(got.IDs) != len(want[i].IDs) {
					t.Errorf("goroutine %d: case %d differs", g, i)
					return
				}
			}
		}()
	}
	wg.Wait()
}

// TOK-033, NFA-021
func FuzzEncode(f *testing.F) {
	uni := loadTiny(f, "unigram")
	wp := loadTiny(f, "wordpiece")
	for _, s := range []string{"", "Lea trinkt Kaffee.", "ä́", "👨‍👩‍👧", "\xff\xfe", "İ  \t\n", "中文"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		for _, tok := range []*Tokenizer{uni, wp} {
			e := tok.Encode(s)
			n := len([]rune(string(mustRunes(s))))
			for i, o := range e.Offsets {
				if o.Start < 0 || o.Start > o.End || o.End > n {
					t.Fatalf("token %d offset %v outside %d runes", i, o, n)
				}
				b := e.ByteOffsets[i]
				if b.Start < 0 || b.Start > b.End || b.End > len(s) {
					t.Fatalf("token %d byte offset %v outside %d bytes", i, b, len(s))
				}
			}
			if got, want := tok.Count(s), e.Len()-2; got != want {
				t.Fatalf("Count = %d, encoding has %d model tokens", got, want)
			}
			_ = tok.Decode(e.IDs, true)
		}
	})
}

func mustRunes(s string) []rune {
	rs, _ := decodeText(s)
	return rs
}

// TOK-033, NFA-021: loading never panics.
func FuzzFromJSON(f *testing.F) {
	for _, name := range []string{"unigram", "wordpiece"} {
		b, err := os.ReadFile(tinyPath(name))
		if err != nil {
			f.Fatal(err)
		}
		f.Add(b)
	}
	f.Add([]byte(`{"normalizer":{"type":"Precompiled","precompiled_charsmap":"CAAAAAAAAAAAAAAA"},"model":{"type":"Unigram","unk_id":0,"vocab":[["a",0]]}}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		tok, err := FromJSON(data)
		if err != nil {
			return
		}
		tok.Encode("Lea trinkt Kaffee im Café Krone 😊 \xff")
	})
}

func BenchmarkEncode(b *testing.B) {
	texts := map[string]string{
		"short": "Lea trinkt Kaffee im Café Krone.",
		"long":  strings.Repeat("Lea trinkt Kaffee im Café Krone und erzählt Jonas von ihrem Tag. ", 8),
	}
	toks := map[string]*Tokenizer{"tiny-unigram": loadTiny(b, "unigram"), "tiny-wordpiece": loadTiny(b, "wordpiece")}
	for _, m := range testcorpus.CandidateModels {
		if p := m.File("tokenizer.json"); p != "" {
			tok, err := Load(p)
			if err != nil {
				b.Fatal(err)
			}
			toks[m.Slug] = tok
		}
	}
	for name, tok := range toks {
		for tn, text := range texts {
			b.Run(name+"/"+tn, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					tok.Encode(text)
				}
			})
		}
	}
}
