package encoder

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/breskos/gopher-embed/internal/qualityset"
	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/tokenize"
)

func embedTexts(t testing.TB, m *Model, tok *tokenize.Tokenizer, texts []string) [][]float32 {
	t.Helper()
	tok = tok.WithTruncation(&tokenize.Truncation{MaxLength: m.MaxTokens()})
	in := make([]Input, len(texts))
	for i, s := range texts {
		e := tok.Encode(s)
		in[i] = Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
	}
	out, err := m.Embed(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// ENC-012, ENC-040, ENC-041: quantize, save, load gives the same model.
func TestQuantizeSaveLoad(t *testing.T) {
	m, tok := loadTiny(t, "wordpiece")
	q := m.Quantize()
	if q.Quantization() != Int8 || m.Quantization() != Float32 {
		t.Fatalf("quantization %q / %q", q.Quantization(), m.Quantization())
	}
	if q.Quantize() == nil || m.w.word == nil {
		t.Fatal("quantizing must not change the original")
	}
	texts := qualityset.Texts()
	want := embedTexts(t, q, tok, texts)

	for _, model := range []*Model{q, m} {
		dir := copyTiny(t)
		if err := model.Save(filepath.Join(dir, GembFile)); err != nil {
			t.Fatal(err)
		}
		os.Remove(filepath.Join(dir, "model.safetensors"))
		loaded, err := Load(dir)
		if err != nil {
			t.Fatal(err)
		}
		if loaded.Quantization() != model.Quantization() {
			t.Errorf("loaded %s, saved %s", loaded.Quantization(), model.Quantization())
		}
		got := embedTexts(t, loaded, tok, texts)
		ref := want
		if model == m {
			ref = embedTexts(t, m, tok, texts)
		}
		for i := range got {
			for k := range got[i] {
				if math.Float32bits(got[i][k]) != math.Float32bits(ref[i][k]) {
					t.Fatalf("%s: text %d differs after save and load", model.Quantization(), i)
				}
			}
		}
	}
	// Deterministic output (IDX-042 for models).
	d1, d2 := t.TempDir(), t.TempDir()
	q.Save(filepath.Join(d1, GembFile))
	q.Save(filepath.Join(d2, GembFile))
	b1, _ := os.ReadFile(filepath.Join(d1, GembFile))
	b2, _ := os.ReadFile(filepath.Join(d2, GembFile))
	if string(b1) != string(b2) {
		t.Error("Save is not deterministic")
	}
	rep := qualityset.Compare(embedTexts(t, m, tok, texts), want)
	t.Logf("tiny model int8: %+v", rep)
}

func TestGembErrors(t *testing.T) {
	m, _ := loadTiny(t, "wordpiece")
	save := func() (string, []byte) {
		dir := copyTiny(t)
		os.Remove(filepath.Join(dir, "model.safetensors"))
		if err := m.Quantize().Save(filepath.Join(dir, GembFile)); err != nil {
			t.Fatal(err)
		}
		b, _ := os.ReadFile(filepath.Join(dir, GembFile))
		return dir, b
	}
	dir, b := save()
	b[len(b)/2] ^= 0xff
	os.WriteFile(filepath.Join(dir, GembFile), b, 0o644)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("damaged file: %v", err)
	}
	dir, _ = save()
	cfg, _ := os.ReadFile(filepath.Join(dir, "config.json"))
	os.WriteFile(filepath.Join(dir, "config.json"), []byte(string(cfg[:len(cfg)-2])+`,"layer_norm_eps":1e-5}`), 0o644)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("other config.json: %v", err)
	}
	dir, _ = save()
	os.WriteFile(filepath.Join(dir, GembFile), []byte("short"), 0o644)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("short file: %v", err)
	}
}

// ENC-042: quality of int8 against float32 for the candidate models.
func TestQuantizationQualityCandidateModels(t *testing.T) {
	for _, cm := range testcorpus.CandidateModels {
		t.Run(cm.Slug, func(t *testing.T) {
			p := cm.File("model.safetensors")
			if p == "" {
				testcorpus.SkipOrFail(t, "model files of %s not in the Hugging Face cache", cm.Repo)
			}
			dir := filepath.Dir(p)
			m, err := Load(dir)
			if err != nil {
				t.Fatal(err)
			}
			tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
			if err != nil {
				t.Fatal(err)
			}
			texts := qualityset.Texts()
			rep := qualityset.Compare(embedTexts(t, m, tok, texts), embedTexts(t, m.Quantize(), tok, texts))
			t.Logf("int8 vs float32 on %d texts: mean cos %.5f, min %.5f, recall@10 loss %.2f pp",
				len(texts), rep.MeanCosine, rep.MinCosine, 100*rep.RecallLoss)
			if !rep.OK() {
				t.Errorf("ENC-042 violated: %+v", rep)
			}
		})
	}
}

// ENC-013: model.gemb is memory-mapped where possible; mapped, read and
// re-quantized models give bit-identical embeddings, and a quantized copy
// keeps the mapping alive after the original is gone.
func TestGembMemoryMap(t *testing.T) {
	m, tok := loadTiny(t, "wordpiece")
	dir := copyTiny(t)
	if err := m.Quantize().Save(filepath.Join(dir, GembFile)); err != nil {
		t.Fatal(err)
	}
	mapped, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	read, err := Load(dir, WithoutMemoryMap())
	if err != nil {
		t.Fatal(err)
	}
	if read.w.mapped != nil {
		t.Error("WithoutMemoryMap still mapped the file")
	}
	if runtime.GOOS == "darwin" || runtime.GOOS == "linux" {
		if mapped.w.mapped == nil {
			t.Error("model.gemb not mapped")
		}
	}
	texts := qualityset.Texts()
	a, b := embedTexts(t, mapped, tok, texts), embedTexts(t, read, tok, texts)
	copyOf := mapped.Quantize()
	mapped = nil
	runtime.GC()
	runtime.GC()
	c := embedTexts(t, copyOf, tok, texts)
	for i := range a {
		if !sameBits(a[i], b[i]) || !sameBits(a[i], c[i]) {
			t.Fatalf("text %d: mapped, read and copied models differ", i)
		}
	}
}

func TestViews(t *testing.T) {
	buf := make([]byte, 13)
	binary.LittleEndian.PutUint32(buf[1:], math.Float32bits(1.5))
	binary.LittleEndian.PutUint32(buf[5:], math.Float32bits(-2))
	// Unaligned: decoded copy.
	if got := viewFloat32(buf[1:9]); len(got) != 2 || got[0] != 1.5 || got[1] != -2 {
		t.Errorf("viewFloat32 unaligned = %v", got)
	}
	if got := viewFloat32(nil); got == nil || len(got) != 0 {
		t.Errorf("viewFloat32(nil) = %v", got)
	}
	if got := viewInt8([]byte{0xff, 1}); got[0] != -1 || got[1] != 1 {
		t.Errorf("viewInt8 = %v", got)
	}
	if got := viewInt8(nil); got == nil || len(got) != 0 {
		t.Errorf("viewInt8(nil) = %v", got)
	}
}
