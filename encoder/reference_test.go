package encoder

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/tokenize"
)

// Tolerances of ENC-050.
const (
	minCosine = 0.9999
	maxAbsErr = 1e-4
)

// embedCorpus tokenizes the corpus like sentence-transformers (truncation
// to max_seq_length) and embeds it in one batch.
func embedCorpus(t *testing.T, m *Model, tok *tokenize.Tokenizer, prefix string) (ids []string, vecs [][]float32) {
	t.Helper()
	cases, err := testcorpus.Corpus()
	if err != nil {
		t.Fatal(err)
	}
	tok = tok.WithTruncation(&tokenize.Truncation{MaxLength: m.MaxTokens()})
	inputs := make([]Input, len(cases))
	for i, c := range cases {
		b, _ := c.Bytes()
		// sentence-transformers strips every text before tokenizing.
		e := tok.Encode(prefix + tokenize.TrimSpacePython(string(b)))
		inputs[i] = Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
		ids = append(ids, c.ID)
	}
	vecs, err = m.Embed(context.Background(), inputs)
	if err != nil {
		t.Fatal(err)
	}
	return ids, vecs
}

func compareVectors(t *testing.T, ids []string, got, want [][]float32) {
	t.Helper()
	worstCos, worstAbs := 1.0, 0.0
	for i := range want {
		var dot, ng, nw float64
		for k := range want[i] {
			g, w := float64(got[i][k]), float64(want[i][k])
			dot += g * w
			ng += g * g
			nw += w * w
			worstAbs = math.Max(worstAbs, math.Abs(g-w))
			if d := math.Abs(g - w); d > maxAbsErr {
				t.Errorf("%s[%d]: %v, want %v (|Δ| = %.2g)", ids[i], k, g, w, d)
				break
			}
		}
		cos := dot / math.Sqrt(ng*nw)
		worstCos = math.Min(worstCos, cos)
		if cos < minCosine {
			t.Errorf("%s: cosine %.6f < %v", ids[i], cos, minCosine)
		}
	}
	t.Logf("worst cosine %.7f, worst |Δ| %.2g over %d texts", worstCos, worstAbs, len(want))
}

// ENC-050, ENC-052: the tiny float16 BERT model in the repository.
func TestReferenceTinyModel(t *testing.T) {
	dir := filepath.Join(testcorpus.TinyModelDir(), "wordpiece")
	m, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	meta, want, err := testcorpus.EmbedReference(filepath.Join(dir, "reference"))
	if err != nil {
		t.Fatal(err)
	}
	if m.MaxTokens() != meta.MaxSeqLength {
		t.Errorf("MaxTokens = %d, reference max_seq_length = %d", m.MaxTokens(), meta.MaxSeqLength)
	}
	ids, got := embedCorpus(t, m, tok, "")
	compareVectors(t, ids, got, want)
}

// Layer by layer against the Python hidden states, to locate errors.
func TestReferenceTinyHiddenStates(t *testing.T) {
	dir := filepath.Join(testcorpus.TinyModelDir(), "wordpiece")
	m, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "reference", "hidden_states.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Cases map[string]struct {
			InputIDs     []int         `json:"input_ids"`
			HiddenStates [][][]float64 `json:"hidden_states"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	for id, c := range ref.Cases {
		states, err := m.HiddenStates(context.Background(), Input{IDs: c.InputIDs})
		if err != nil {
			t.Fatal(err)
		}
		if len(states) != len(c.HiddenStates) {
			t.Fatalf("%s: %d states, want %d", id, len(states), len(c.HiddenStates))
		}
		H := m.Dim()
		for l, want := range c.HiddenStates {
			worst := 0.0
			for tkn, row := range want {
				for k, w := range row {
					worst = math.Max(worst, math.Abs(float64(states[l][tkn*H+k])-w))
				}
			}
			if worst > maxAbsErr {
				t.Errorf("%s layer %d: max |Δ| %.2g", id, l, worst)
			}
		}
	}
}

// ENC-050: the candidate models, if their files are in the Hugging Face
// cache (CI downloads them).
func TestReferenceCandidateModels(t *testing.T) {
	prefixes := map[string]string{} // the reference embeds without role prefix
	for _, cm := range testcorpus.CandidateModels {
		t.Run(cm.Slug, func(t *testing.T) {
			path := cm.File("model.safetensors")
			if path == "" {
				testcorpus.SkipOrFail(t, "model.safetensors of %s@%s not in the Hugging Face cache", cm.Repo, cm.Revision)
			}
			dir := filepath.Dir(path)
			m, err := Load(dir)
			if err != nil {
				t.Fatal(err)
			}
			tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
			if err != nil {
				t.Fatal(err)
			}
			meta, want, err := testcorpus.EmbedReference(filepath.Join(testcorpus.ReferenceDir(), "embed", cm.Slug))
			if err != nil {
				t.Fatal(err)
			}
			if m.MaxTokens() != meta.MaxSeqLength {
				t.Errorf("MaxTokens = %d, reference max_seq_length = %d", m.MaxTokens(), meta.MaxSeqLength)
			}
			ids, got := embedCorpus(t, m, tok, prefixes[cm.Slug])
			compareVectors(t, ids, got, want)
		})
	}
}

// ENC-002, ENC-010 (BF16), ENC-021 (CLS), ENC-022 (Normalize): the tiny
// XLM-R model.
func TestReferenceTinyXLMR(t *testing.T) {
	dir := filepath.Join(testcorpus.TinyModelDir(), "xlmr")
	m, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if m.Config().Architecture != XLMRoberta || m.Pooling() != PoolCLS || !m.Normalized() || m.MaxTokens() != 64 {
		t.Errorf("config %+v, pooling %v, normalized %v, max tokens %d", m.Config(), m.Pooling(), m.Normalized(), m.MaxTokens())
	}
	tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	_, want, err := testcorpus.EmbedReference(filepath.Join(dir, "reference"))
	if err != nil {
		t.Fatal(err)
	}
	ids, got := embedCorpus(t, m, tok, "")
	compareVectors(t, ids, got, want)
}
