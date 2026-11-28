package nli

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"

	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/stats"
	"github.com/breskos/gopher-embed/tokenize"
)

// ErrNoClassifier means the model directory has no sequence classification
// head, so it cannot classify pairs.
var ErrNoClassifier = errors.New("nli: model has no classification head")

// Pair is a premise and a hypothesis (RNK-010).
type Pair struct {
	Premise    string
	Hypothesis string
}

// Result is the classification of one pair (RNK-012).
type Result struct {
	// Label is the label with the highest probability.
	Label string
	// Probs holds the probability of every label; they sum to 1.
	Probs map[string]float32
}

// Model classifies pairs. It is immutable after Load and safe for concurrent
// use, like the encoder it wraps.
type Model struct {
	enc    *encoder.Model
	tok    *tokenize.Tokenizer
	labels []string
}

// Load reads the model package in dir (see the package documentation) and
// fails with ErrNoClassifier if the model has no classification head.
// Options are passed to encoder.Load, for example encoder.WithWorkers.
func Load(dir string, opts ...encoder.Option) (*Model, error) {
	enc, err := encoder.Load(dir, opts...)
	if err != nil {
		return nil, err
	}
	if !enc.HasClassifier() {
		return nil, fmt.Errorf("%w in %s", ErrNoClassifier, dir)
	}
	tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("nli: tokenizer: %w", err)
	}
	tok = tok.WithTruncation(&tokenize.Truncation{MaxLength: enc.MaxTokens()})
	return &Model{enc: enc, tok: tok, labels: enc.Labels()}, nil
}

// Labels returns the label names in the order of the model's outputs.
func (m *Model) Labels() []string { return append([]string(nil), m.labels...) }

// Classify classifies one pair.
func (m *Model) Classify(ctx context.Context, premise, hypothesis string) (Result, error) {
	res, err := m.ClassifyBatch(ctx, []Pair{{Premise: premise, Hypothesis: hypothesis}})
	if err != nil {
		return Result{}, err
	}
	return res[0], nil
}

// ClassifyBatch classifies several pairs in one call. The result has the same
// order as pairs. An empty input gives an empty result.
func (m *Model) ClassifyBatch(ctx context.Context, pairs []Pair) ([]Result, error) {
	var out []Result
	err := stats.Time(stats.OpNLI, len(pairs), func() error {
		var err error
		out, err = m.classifyBatch(ctx, pairs)
		return err
	})
	return out, err
}

func (m *Model) classifyBatch(ctx context.Context, pairs []Pair) ([]Result, error) {
	if len(pairs) == 0 {
		return nil, nil
	}
	inputs := make([]encoder.Input, len(pairs))
	for i, p := range pairs {
		e, err := m.tok.EncodePair(p.Premise, p.Hypothesis)
		if err != nil {
			return nil, fmt.Errorf("nli: pair %d: %w", i, err)
		}
		inputs[i] = encoder.Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
	}
	logits, err := m.enc.Classify(ctx, inputs)
	if err != nil {
		return nil, err
	}
	out := make([]Result, len(pairs))
	for i, l := range logits {
		probs := encoder.Softmax(l)
		r := Result{Probs: make(map[string]float32, len(m.labels))}
		best := 0
		for j, name := range m.labels {
			r.Probs[name] = probs[j]
			if probs[j] > probs[best] {
				best = j
			}
		}
		r.Label = m.labels[best]
		out[i] = r
	}
	return out, nil
}
