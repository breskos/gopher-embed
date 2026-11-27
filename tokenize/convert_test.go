package tokenize

import (
	"encoding/binary"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
)

func TestSplitLines(t *testing.T) {
	for in, want := range map[string][]string{
		"":              nil,
		"a":             {"a"},
		"a\n":           {"a"},
		"a\r\nb\rc\n\n": {"a", "b", "c", ""},
		"\n":            {""},
	} {
		if got := splitLines(in); !reflect.DeepEqual(got, want) {
			t.Errorf("splitLines(%q) = %q, want %q", in, got, want)
		}
	}
}

// TOK-002: LoadDir prefers tokenizer.json, then sentencepiece.bpe.model,
// then vocab.txt.
func TestLoadDirOrder(t *testing.T) {
	dir := t.TempDir()
	if _, err := LoadDir(dir); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("empty dir: err = %v, want ErrNotExist", err)
	}
	vocab, err := os.ReadFile(filepath.Join(testcorpus.TinyModelDir(), "vocab", VocabTxt))
	if err != nil {
		t.Fatal(err)
	}
	write := func(name string, data []byte) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(VocabTxt, vocab)
	tok, err := LoadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	// Without tokenizer_config.json the BertTokenizer defaults apply:
	// lowercase.
	if got := tok.Encode("Lea").Tokens[1]; got != "lea" && !strings.HasPrefix(got, "l") {
		t.Errorf("default vocab tokenizer is not lowercasing: %q", got)
	}
	spm, err := os.ReadFile(filepath.Join(testcorpus.TinyModelDir(), "spm", SentencePiece))
	if err != nil {
		t.Fatal(err)
	}
	write(SentencePiece, spm)
	tok, err = LoadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if tok.Encode("x").Tokens[0] != "<s>" {
		t.Error("sentencepiece.bpe.model not preferred over vocab.txt")
	}
	tj, err := os.ReadFile(filepath.Join(testcorpus.TinyModelDir(), "wordpiece", TokenizerJSON))
	if err != nil {
		t.Fatal(err)
	}
	write(TokenizerJSON, tj)
	tok, err = LoadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if tok.Encode("x").Tokens[0] != "[CLS]" {
		t.Error("tokenizer.json not preferred")
	}
}

func TestLoadDirErrors(t *testing.T) {
	cases := map[string]map[string]string{
		"broken json":        {TokenizerJSON: "{"},
		"broken spm":         {SentencePiece: "\xff"},
		"broken config":      {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n", TokenizerConfig: "{"},
		"config bool":        {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n", TokenizerConfig: `{"do_lower_case": "yes"}`},
		"config chinese":     {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n", TokenizerConfig: `{"tokenize_chinese_chars": 1}`},
		"config accents":     {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n", TokenizerConfig: `{"strip_accents": "no"}`},
		"config token":       {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n", TokenizerConfig: `{"unk_token": 5}`},
		"config missing unk": {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n", TokenizerConfig: `{"unk_token": {"content": "<unk>"}}`},
		"duplicate":          {VocabTxt: "[UNK]\n[CLS]\n[SEP]\n[UNK]\n"},
		"empty":              {VocabTxt: ""},
	}
	for name, files := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			for f, content := range files {
				if err := os.WriteFile(filepath.Join(dir, f), []byte(content), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			_, err := LoadDir(dir)
			if !errors.Is(err, ErrCorrupt) && !errors.Is(err, ErrUnsupported) {
				t.Fatalf("err = %v, want ErrCorrupt or ErrUnsupported", err)
			}
		})
	}
}

// tokenizer_config.json: AddedToken objects, strip_accents and cased
// vocabularies are read.
func TestVocabOptionsFromConfig(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, TokenizerConfig)
	cfg := `{"do_lower_case": false, "strip_accents": true, "tokenize_chinese_chars": false,
		"unk_token": {"content": "<unk>", "lstrip": false}, "cls_token": "<cls>", "pad_token": null}`
	if err := os.WriteFile(p, []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	opts, err := vocabOptionsFromConfig(p)
	if err != nil {
		t.Fatal(err)
	}
	if opts.Lowercase || opts.ChineseChars || opts.StripAccents == nil || !*opts.StripAccents ||
		opts.Unk != "<unk>" || opts.CLS != "<cls>" || opts.Pad != "[PAD]" {
		t.Errorf("options = %+v", opts)
	}
	tok, err := FromVocab([]byte("<unk>\n<cls>\n[SEP]\ncafe\n"), opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("Café x").Tokens; !reflect.DeepEqual(got, []string{"<cls>", "<unk>", "<unk>", "[SEP]"}) {
		t.Errorf("tokens = %q", got)
	}
	// With accents stripped and lowercase, "Café" becomes "cafe".
	lower := true
	opts.Lowercase, opts.StripAccents = lower, nil
	tok, err = FromVocab([]byte("<unk>\n<cls>\n[SEP]\ncafe\n"), opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("Café").Tokens; !reflect.DeepEqual(got, []string{"<cls>", "cafe", "[SEP]"}) {
		t.Errorf("tokens = %q", got)
	}
	if _, err := vocabOptionsFromConfig(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("missing config: no error")
	}
}

// protoBytes builds a protobuf message from fields for tests.
type protoField struct {
	field, wire int
	v           uint64
	b           []byte
}

func protoBytes(fields ...protoField) []byte {
	var out []byte
	for _, f := range fields {
		out = binary.AppendUvarint(out, uint64(f.field<<3|f.wire))
		switch f.wire {
		case 0:
			out = binary.AppendUvarint(out, f.v)
		case 1:
			out = binary.LittleEndian.AppendUint64(out, f.v)
		case 2:
			out = binary.AppendUvarint(out, uint64(len(f.b)))
			out = append(out, f.b...)
		case 5:
			out = binary.LittleEndian.AppendUint32(out, uint32(f.v))
		}
	}
	return out
}

func spmPieceBytes(piece string, typ uint64) []byte {
	return protoBytes(protoField{1, 2, 0, []byte(piece)}, protoField{2, 5, 0x3f800000, nil}, protoField{3, 0, typ, nil})
}

// A user-defined piece becomes a non-special added token, unknown fields
// are skipped, and models other than Unigram are refused.
func TestFromSentencePieceSynthetic(t *testing.T) {
	model := protoBytes(
		protoField{1, 2, 0, spmPieceBytes("<unk>", 2)},
		protoField{1, 2, 0, spmPieceBytes("<s>", 3)},
		protoField{1, 2, 0, spmPieceBytes("</s>", 3)},
		protoField{1, 2, 0, spmPieceBytes("▁ab", 1)},
		protoField{1, 2, 0, spmPieceBytes("<city>", 4)},
		protoField{2, 2, 0, protoBytes(protoField{3, 0, 1, nil}, protoField{40, 0, 0, nil})},
		protoField{3, 2, 0, protoBytes(protoField{1, 2, 0, []byte("identity")})},
		protoField{7, 1, 42, nil}, // unknown fixed64 field
	)
	tok, err := FromSentencePiece(model)
	if err != nil {
		t.Fatal(err)
	}
	enc := tok.Encode("ab<city>  ")
	if want := []string{"<s>", "▁ab", "<city>", "</s>"}; !reflect.DeepEqual(enc.Tokens, want) {
		t.Errorf("tokens = %q, want %q", enc.Tokens, want)
	}
	if tok.specialIDs[enc.IDs[2]] {
		t.Error("user-defined piece is special")
	}

	bpeModel := append(append([]byte(nil), model...), protoBytes(protoField{2, 2, 0, protoBytes(protoField{3, 0, 2, nil})})...)
	if _, err := FromSentencePiece(bpeModel); !errors.Is(err, ErrUnsupported) {
		t.Errorf("BPE model: err = %v, want ErrUnsupported", err)
	}
	if _, err := FromSentencePiece(protoBytes(protoField{1, 2, 0, spmPieceBytes("<unk>", 2)})); !errors.Is(err, ErrCorrupt) {
		t.Errorf("too few pieces: err = %v", err)
	}
	for name, data := range map[string][]byte{
		"bad key":      {0x80},
		"bad varint":   {0x08, 0x80},
		"short 64":     {0x09, 1, 2},
		"bad length":   {0x0a, 5, 1},
		"short 32":     {0x0d, 1},
		"wire type":    {0x0b},
		"field zero":   {0x00, 0x01},
		"bad piece":    protoBytes(protoField{1, 2, 0, []byte{0x80}}),
		"bad trainer":  protoBytes(protoField{2, 2, 0, []byte{0x80}}),
		"bad normspec": protoBytes(protoField{3, 2, 0, []byte{0x80}}),
	} {
		if _, err := FromSentencePiece(data); !errors.Is(err, ErrCorrupt) {
			t.Errorf("%s: err = %v, want ErrCorrupt", name, err)
		}
	}
}

// Older tokenizer.json files (GPT-2) have no model type.
func TestModelTypeInferred(t *testing.T) {
	for _, c := range []struct{ json, want string }{
		{`{"vocab": {}, "merges": []}`, "BPE"},
		{`{"vocab": {}, "unk_token": "[UNK]", "max_input_chars_per_word": 100}`, "WordPiece"},
		{`{"vocab": [], "unk_id": 0}`, "Unigram"},
	} {
		got, err := modelType([]byte(c.json))
		if err != nil || got != c.want {
			t.Errorf("modelType(%s) = %q, %v; want %q", c.json, got, err, c.want)
		}
	}
	for _, bad := range []string{`{"vocab": {}}`, `[]`} {
		if _, err := modelType([]byte(bad)); !errors.Is(err, ErrCorrupt) {
			t.Errorf("modelType(%s): err = %v", bad, err)
		}
	}
}

func FuzzFromSentencePiece(f *testing.F) {
	f.Add(protoBytes(
		protoField{1, 2, 0, spmPieceBytes("<unk>", 2)},
		protoField{1, 2, 0, spmPieceBytes("<s>", 3)},
		protoField{1, 2, 0, spmPieceBytes("</s>", 3)},
		protoField{1, 2, 0, spmPieceBytes("a", 1)},
	))
	f.Add([]byte{0x0a, 0x00})
	f.Fuzz(func(t *testing.T, data []byte) {
		tok, err := FromSentencePiece(data)
		if err != nil {
			return
		}
		tok.Encode("Hallo Welt")
	})
}

func FuzzFromVocab(f *testing.F) {
	f.Add([]byte("[UNK]\n[CLS]\n[SEP]\nhallo\n##welt\n"))
	f.Fuzz(func(t *testing.T, data []byte) {
		tok, err := FromVocab(data, DefaultVocabOptions())
		if err != nil {
			return
		}
		tok.Encode("Hallo Welt")
	})
}
