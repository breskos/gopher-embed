package nli

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
)

// tinyDir is the tiny DeBERTa-v2 classifier of the test corpus (random
// weights, 3 labels); the tests check structure and consistency, not
// the numbers of a real model.
var tinyDir = filepath.Join("..", "testdata", "tinymodel", "deberta")

var tinyPairs = []Pair{
	{"Lea trinkt Kaffee im Café Krone.", "Lea trinkt etwas."},
	{"Der Bus nach Hamburg fährt um acht.", "Es regnet."},
	{"Ein Hund läuft im Park.", "Ein Tier bewegt sich draußen."},
	{"A man is eating.", "Nobody is eating."},
	{"Kurz.", "Noch kürzer."},
}

// RNK-010, RNK-012: one probability per label, summing to 1.
func TestClassifyProbabilities(t *testing.T) {
	m, err := Load(tinyDir)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"entailment", "neutral", "contradiction"}
	if got := m.Labels(); !reflect.DeepEqual(got, want) {
		t.Fatalf("labels %v, want %v", got, want)
	}
	res, err := m.ClassifyBatch(context.Background(), tinyPairs)
	if err != nil {
		t.Fatal(err)
	}
	for i, r := range res {
		if len(r.Probs) != len(want) {
			t.Fatalf("pair %d: %d probabilities", i, len(r.Probs))
		}
		sum := 0.0
		best := ""
		for _, name := range want {
			p, ok := r.Probs[name]
			if !ok || p < 0 || p > 1 {
				t.Fatalf("pair %d: probability %q = %v", i, name, p)
			}
			sum += float64(p)
			if best == "" || p > r.Probs[best] {
				best = name
			}
		}
		if math.Abs(sum-1) > 1e-5 {
			t.Errorf("pair %d: probabilities sum to %v", i, sum)
		}
		if r.Label != best {
			t.Errorf("pair %d: Label %q, highest probability %q", i, r.Label, best)
		}
	}
}

// RNK-010: a pair gets the same probabilities alone and in any batch.
func TestBatchEqualsSingle(t *testing.T) {
	m, err := Load(tinyDir)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	batch, err := m.ClassifyBatch(ctx, tinyPairs)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range tinyPairs {
		single, err := m.Classify(ctx, p.Premise, p.Hypothesis)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(single, batch[i]) {
			t.Errorf("pair %d: single %v, batch %v", i, single, batch[i])
		}
	}
}

func TestEmptyBatch(t *testing.T) {
	m, err := Load(tinyDir)
	if err != nil {
		t.Fatal(err)
	}
	res, err := m.ClassifyBatch(context.Background(), nil)
	if err != nil || len(res) != 0 {
		t.Fatalf("got %v, %v", res, err)
	}
}

// Labels returns a copy: changing it does not change the model.
func TestLabelsIsCopy(t *testing.T) {
	m, err := Load(tinyDir)
	if err != nil {
		t.Fatal(err)
	}
	m.Labels()[0] = "changed"
	if m.Labels()[0] != "entailment" {
		t.Fatal("Labels exposes the model's slice")
	}
}

// A model without a classification head is rejected with ErrNoClassifier.
func TestLoadWithoutClassifier(t *testing.T) {
	_, err := Load(filepath.Join("..", "testdata", "tinymodel", "wordpiece"))
	if !errors.Is(err, ErrNoClassifier) {
		t.Fatalf("got %v, want ErrNoClassifier", err)
	}
}

// OFE-04: the real mDeBERTa-v3 NLI model, when it is in the Hugging Face
// cache (fails in CI, see testcorpus.SkipOrFail). Checks the contract on
// German sentences; the logits themselves are checked against transformers
// in package encoder.
func TestRealModelContract(t *testing.T) {
	nm := testcorpus.NLIModel
	path := nm.File("model.safetensors")
	if path == "" {
		testcorpus.SkipOrFail(t, "model.safetensors of %s@%s not in the Hugging Face cache", nm.Repo, nm.Revision)
	}
	m, err := Load(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	res, err := m.ClassifyBatch(context.Background(), []Pair{
		{"Ein Hund läuft im Park.", "Ein Hund rennt draußen."},
		{"Ein Hund läuft im Park.", "Es regnet in Berlin."},
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, r := range res {
		sum := float32(0)
		for _, p := range r.Probs {
			sum += p
		}
		if math.Abs(float64(sum)-1) > 1e-4 {
			t.Errorf("pair %d: probabilities sum to %v", i, sum)
		}
		t.Logf("pair %d: %s %v", i, r.Label, r.Probs)
	}
}
