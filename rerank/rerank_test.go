package rerank

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
)

// RNK-001: the switch maps to the pinned revisions of the tested models.
func TestSizePins(t *testing.T) {
	want := map[Size]testcorpus.Model{Large: testcorpus.BGEReranker, Small: testcorpus.MMARCOReranker}
	for s, m := range want {
		repo, sha, err := s.Repo()
		if err != nil {
			t.Fatal(err)
		}
		if repo != m.Repo || sha != m.Revision {
			t.Errorf("%s: %s@%s, want %s@%s", s, repo, sha, m.Repo, m.Revision)
		}
		if got := models[s].name; got != m.Slug {
			t.Errorf("%s: directory %q, want %q", s, got, m.Slug)
		}
	}
}

func TestParseSize(t *testing.T) {
	for in, want := range map[string]Size{"large": Large, "small": Small} {
		got, err := ParseSize(in)
		if err != nil || got != want {
			t.Errorf("ParseSize(%q) = %v, %v; want %v", in, got, err, want)
		}
		if got.String() != in {
			t.Errorf("%v.String() = %q, want %q", got, got.String(), in)
		}
	}
	if _, err := ParseSize("medium"); !errors.Is(err, ErrUnknownSize) {
		t.Errorf("ParseSize(medium): %v, want ErrUnknownSize", err)
	}
	if _, err := Setup(context.Background(), t.TempDir(), Size(0)); !errors.Is(err, ErrUnknownSize) {
		t.Errorf("Setup with zero size: %v, want ErrUnknownSize", err)
	}
}

// loadCached loads a model from the Hugging Face cache, or skips. Setup
// itself is not called: it would download the model when it is missing.
func loadCached(t *testing.T, m testcorpus.Model) *Reranker {
	t.Helper()
	path := m.File("model.safetensors")
	if path == "" {
		testcorpus.SkipOrFail(t, "model.safetensors of %s@%s not in the Hugging Face cache", m.Repo, m.Revision)
	}
	r, err := Load(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// The relevant passage of each query must score higher than the unrelated
// one, with both models.
func TestScoreOrdersRelevantFirst(t *testing.T) {
	const query = "Wie lange dauert die Bahnfahrt von Berlin nach München?"
	passages := []string{
		"Schurwolle stammt von Schafen und eignet sich gut für warme Winterpullover.",
		"Der ICE braucht von Berlin nach München etwa vier Stunden und dreißig Minuten.",
		"Die Zugspitze ist mit 2962 Metern der höchste Berg Deutschlands.",
	}
	for _, m := range []testcorpus.Model{testcorpus.BGEReranker, testcorpus.MMARCOReranker} {
		t.Run(m.Slug, func(t *testing.T) {
			r := loadCached(t, m)
			scores, err := r.Score(context.Background(), query, passages)
			if err != nil {
				t.Fatal(err)
			}
			if len(scores) != len(passages) {
				t.Fatalf("%d scores for %d passages", len(scores), len(passages))
			}
			if scores[1] <= scores[0] || scores[1] <= scores[2] {
				t.Errorf("relevant passage not ranked first: %v", scores)
			}
			t.Logf("scores: %v", scores)
		})
	}
}

// A passage scores the same alone and in a batch: pairs are not padded
// together (like encoder.Classify).
func TestScoreIndependentOfBatch(t *testing.T) {
	r := loadCached(t, testcorpus.MMARCOReranker)
	ctx := context.Background()
	const query = "Welche Zutaten braucht man für Pfannkuchen?"
	var passages []string
	for i := 0; i < batch+2; i++ {
		passages = append(passages, "Für den Teig werden Mehl, Milch, Eier und eine Prise Salz verrührt.")
		passages = append(passages, "Die Zugspitze ist mit 2962 Metern der höchste Berg Deutschlands.")
	}
	all, err := r.Score(ctx, query, passages)
	if err != nil {
		t.Fatal(err)
	}
	one, err := r.Score(ctx, query, passages[:1])
	if err != nil {
		t.Fatal(err)
	}
	if d := all[0] - one[0]; d > 1e-4 || d < -1e-4 {
		t.Errorf("score alone %v, in a batch %v", one[0], all[0])
	}
	empty, err := r.Score(ctx, query, nil)
	if err != nil || len(empty) != 0 {
		t.Errorf("empty passages: %v, %v", empty, err)
	}
}
