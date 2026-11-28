package encoder

import (
	"context"
	"math"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/tokenize"
)

// RNK-001, ADR-021: XLM-R sequence classification (RobertaClassificationHead)
// of the two rerankers. The Go tokenizer must produce the Python token IDs
// for every (query, passage) pair, and the logits must match transformers
// within 1e-4. Both models are skipped if they are not in the Hugging Face cache.
func TestReferenceRerankModels(t *testing.T) {
	for _, rm := range []testcorpus.Model{testcorpus.BGEReranker, testcorpus.MMARCOReranker} {
		t.Run(rm.Slug, func(t *testing.T) {
			path := rm.File("model.safetensors")
			if path == "" {
				testcorpus.SkipOrFail(t, "model.safetensors of %s@%s not in the Hugging Face cache", rm.Repo, rm.Revision)
			}
			dir := filepath.Dir(path)
			m, err := Load(dir)
			if err != nil {
				t.Fatal(err)
			}
			if !m.HasClassifier() {
				t.Fatal("no classification head loaded")
			}
			if got := m.Config().Architecture; got != XLMRoberta {
				t.Fatalf("architecture %v, want XLM-R", got)
			}
			tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
			if err != nil {
				t.Fatal(err)
			}
			meta, pairs, err := testcorpus.RerankReference(rm.Slug)
			if err != nil {
				t.Fatal(err)
			}
			if meta.NumLabels != m.Config().NumLabels {
				t.Fatalf("labels %d, reference %d", m.Config().NumLabels, meta.NumLabels)
			}
			tok = tok.WithTruncation(&tokenize.Truncation{MaxLength: m.MaxTokens()})
			inputs := make([]Input, len(pairs))
			for i, p := range pairs {
				e, err := tok.EncodePair(p.Query, p.Passage)
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(e.IDs, p.IDs) {
					t.Errorf("pair %d: token IDs differ from Python\n got %v\nwant %v", i, e.IDs, p.IDs)
				}
				inputs[i] = Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
			}
			got, err := m.Classify(context.Background(), inputs)
			if err != nil {
				t.Fatal(err)
			}
			worst := 0.0
			for i, logits := range got {
				if len(logits) != len(pairs[i].Logits) {
					t.Fatalf("pair %d: %d logits, want %d", i, len(logits), len(pairs[i].Logits))
				}
				for c := range logits {
					worst = math.Max(worst, math.Abs(float64(logits[c])-pairs[i].Logits[c]))
				}
			}
			t.Logf("%d pairs: logits max |Δ| %.2g", len(pairs), worst)
			if worst > maxAbsErr {
				t.Errorf("logits: max |Δ| %.2g > %v", worst, maxAbsErr)
			}
		})
	}
}
