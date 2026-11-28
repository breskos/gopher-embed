package encoder

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
	"time"

	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/tokenize"
)

// loadNLIModel loads the OFE-04 NLI model from the Hugging Face cache, or
// skips (fails in CI, see testcorpus.SkipOrFail).
func loadNLIModel(t *testing.T) (*Model, *tokenize.Tokenizer) {
	t.Helper()
	nm := testcorpus.NLIModel
	path := nm.File("model.safetensors")
	if path == "" {
		testcorpus.SkipOrFail(t, "model.safetensors of %s@%s not in the Hugging Face cache", nm.Repo, nm.Revision)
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
	return m, tok
}

// nliPairs returns how many PAWS-X pairs the logits test runs:
// GOPHER_EMBED_NLI_PAIRS=all (or a number) for more than the default 48,
// which keeps the test at a few seconds.
func nliPairs(t *testing.T, total int) int {
	switch v := os.Getenv("GOPHER_EMBED_NLI_PAIRS"); v {
	case "":
		return min(48, total)
	case "all":
		return total
	default:
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			t.Fatalf("GOPHER_EMBED_NLI_PAIRS=%q", v)
		}
		return min(n, total)
	}
}

// ENC-004, ENC-050, OFE-04: mDeBERTa-v3 NLI on German PAWS-X pairs. The Go
// tokenizer must produce the Python token IDs for every pair, and the logits
// must match transformers within 1e-4. With all 2000 pairs, accuracy and F1
// (paraphrase = entailment wins) must equal the Python values.
func TestReferenceNLIModel(t *testing.T) {
	m, tok := loadNLIModel(t)
	meta, rows, err := testcorpus.NLIReference(testcorpus.NLIModel.Slug)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(m.Labels(), meta.Labels) {
		t.Fatalf("labels %v, reference %v", m.Labels(), meta.Labels)
	}
	tok = tok.WithTruncation(&tokenize.Truncation{MaxLength: m.MaxTokens()})
	inputs := make([]Input, len(rows))
	for i, r := range rows {
		e, err := tok.EncodePair(r.Sentence1, r.Sentence2)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(e.IDs, r.IDs) {
			t.Errorf("pair %d: token IDs differ from Python\n got %v\nwant %v", r.ID, e.IDs, r.IDs)
		}
		inputs[i] = Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
	}
	n := nliPairs(t, len(rows))
	ent := 0
	for i, l := range meta.Labels {
		if l == "entailment" {
			ent = i
		}
	}
	const batch = 16
	worst := 0.0
	var tp, fp, fn, correct, tokens int
	var elapsed time.Duration
	for b := 0; b < n; b += batch {
		in := inputs[b:min(b+batch, n)]
		start := time.Now()
		got, err := m.Classify(context.Background(), in)
		elapsed += time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		for k, logits := range got {
			r := rows[b+k]
			tokens += len(in[k].IDs)
			pred, want := 0, 0
			for c := range logits {
				worst = math.Max(worst, math.Abs(float64(logits[c])-r.Logits[c]))
				if logits[c] > logits[pred] {
					pred = c
				}
				if r.Logits[c] > r.Logits[want] {
					want = c
				}
			}
			if pred != want {
				t.Errorf("pair %d: predicted %s, transformers %s", r.ID, meta.Labels[pred], meta.Labels[want])
			}
			yes, gold := pred == ent, r.Label == 1
			if yes == gold {
				correct++
			}
			switch {
			case yes && gold:
				tp++
			case yes:
				fp++
			case gold:
				fn++
			}
		}
	}
	if worst > maxAbsErr {
		t.Errorf("logits: max |Δ| %.2g > %v", worst, maxAbsErr)
	}
	prec, rec := float64(tp)/math.Max(float64(tp+fp), 1), float64(tp)/math.Max(float64(tp+fn), 1)
	f1 := 2 * prec * rec / math.Max(prec+rec, 1e-9)
	acc := float64(correct) / float64(n)
	t.Logf("%d pairs (%d tokens): logits max |Δ| %.2g; %.1f ms/pair; accuracy %.4f, F1 %.4f",
		n, tokens, worst, float64(elapsed.Microseconds())/1000/float64(n), acc, f1)
	if n == len(rows) {
		if math.Abs(acc-meta.Accuracy) > 1e-4 || math.Abs(f1-meta.F1) > 1e-4 {
			t.Errorf("accuracy %.4f, F1 %.4f; Python %.4f, %.4f", acc, f1, meta.Accuracy, meta.F1)
		}
	}
}

// Layer by layer for the shortest PAWS-X pair, to locate errors.
func TestReferenceNLIHiddenStates(t *testing.T) {
	m, _ := loadNLIModel(t)
	meta, rows, err := testcorpus.NLIReference(testcorpus.NLIModel.Slug)
	if err != nil {
		t.Fatal(err)
	}
	want, err := testcorpus.ReadF32Gz(filepath.Join(testcorpus.ReferenceDir(), "nli", testcorpus.NLIModel.Slug, "hidden.f32.gz"))
	if err != nil {
		t.Fatal(err)
	}
	ids := rows[meta.HiddenPair].IDs
	states, err := m.HiddenStates(context.Background(), Input{IDs: ids})
	if err != nil {
		t.Fatal(err)
	}
	size := len(ids) * m.Dim()
	if len(want) != size*len(meta.HiddenLayers) {
		t.Fatalf("reference has %d floats, want %d", len(want), size*len(meta.HiddenLayers))
	}
	for i, l := range meta.HiddenLayers {
		worst := 0.0
		for k, w := range want[i*size : (i+1)*size] {
			worst = math.Max(worst, math.Abs(float64(states[l][k]-w)))
		}
		t.Logf("layer %d: max |Δ| %.2g", l, worst)
		if worst > maxAbsErr {
			t.Errorf("layer %d: max |Δ| %.2g", l, worst)
		}
	}
}
