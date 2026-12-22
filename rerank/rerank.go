// Package rerank scores passages against a query with a cross-encoder (RNK-001,
// ADR-021). A cross-encoder reads the query and one passage together and
// returns one relevance score, so it is slower than the embedding index but
// orders the candidates of a first retrieval much more precisely.
//
// Two models are offered, selected by Size:
//
//   - Large: BAAI/bge-reranker-v2-m3 (XLM-R large, 568M parameters, Apache-2.0).
//   - Small: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (XLM-R, 12 layers of width
//     384, 118M parameters, Apache-2.0).
//
// Setup downloads a model with package fetch at a pinned commit into
// root/<model name> when it is not there yet, then loads it. The library does
// not touch the network after that. Score returns the logit of the single
// output of the model: a higher value means more relevant. Scores are only
// comparable for the same query.
//
// The package uses only the standard library and package encoder. The
// reference values of both models are checked in testdata/reference/rerank.
package rerank

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"

	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/fetch"
	"github.com/breskos/gopher-embed/stats"
	"github.com/breskos/gopher-embed/tokenize"
)

// Size selects a reranker model. The zero value is invalid.
type Size int

const (
	// Large is BAAI/bge-reranker-v2-m3. Best quality, about 2.2 GB of
	// float32 weights.
	Large Size = iota + 1
	// Small is cross-encoder/mmarco-mMiniLMv2-L12-H384-v1. About four times
	// faster than Large on CPU, with a lower score on the same tests.
	Small
)

// ErrUnknownSize is returned for a Size outside Large and Small.
var ErrUnknownSize = errors.New("rerank: unknown size")

// model is a pinned Hugging Face model. The revisions are the commits that
// were tested (see docs/guide-rerank.md); changing one changes the scores.
type model struct {
	name string // directory name below root
	repo string
	sha  string
}

var models = map[Size]model{
	Large: {
		name: "bge-reranker-v2-m3",
		repo: "BAAI/bge-reranker-v2-m3",
		sha:  "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
	},
	Small: {
		name: "mmarco-mminilmv2-l12-h384-v1",
		repo: "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
		sha:  "1427fd652930e4ba29e8149678df786c240d8825",
	},
}

// String returns the name of the size, "large" or "small".
func (s Size) String() string {
	switch s {
	case Large:
		return "large"
	case Small:
		return "small"
	}
	return fmt.Sprintf("Size(%d)", int(s))
}

// ParseSize maps "large" or "small" (as in a command-line switch) to a Size.
func ParseSize(s string) (Size, error) {
	switch s {
	case "large":
		return Large, nil
	case "small":
		return Small, nil
	}
	return 0, fmt.Errorf("%w %q: want large or small", ErrUnknownSize, s)
}

// Repo returns the Hugging Face repository and the pinned commit of the size.
func (s Size) Repo() (repo, sha string, err error) {
	m, ok := models[s]
	if !ok {
		return "", "", fmt.Errorf("%w %d", ErrUnknownSize, int(s))
	}
	return m.repo, m.sha, nil
}

// Reranker scores passages. It is immutable after loading and safe for
// concurrent use, like the encoder it wraps.
type Reranker struct {
	enc *encoder.Model
	tok *tokenize.Tokenizer
	dir string
}

// Setup makes sure the model of size is in root/<model name> at its pinned
// commit (fetch.Ensure; nothing is downloaded if it is already there) and
// loads it. The download runs once; later calls only check the directory.
func Setup(ctx context.Context, root string, size Size) (*Reranker, error) {
	m, ok := models[size]
	if !ok {
		return nil, fmt.Errorf("%w %d", ErrUnknownSize, int(size))
	}
	dir := filepath.Join(root, m.name)
	if err := fetch.Ensure(ctx, fetch.Client{}, m.repo, m.sha, dir, nil); err != nil {
		return nil, fmt.Errorf("rerank: %s: %w", size, err)
	}
	return load(dir)
}

// Load reads a reranker from dir, a model package of the Small or Large
// model (config.json, model.safetensors, tokenizer.json). It does not
// download anything. Use Setup to fetch the package first.
func Load(dir string) (*Reranker, error) { return load(dir) }

func load(dir string) (*Reranker, error) {
	enc, err := encoder.Load(dir)
	if err != nil {
		return nil, fmt.Errorf("rerank: %w", err)
	}
	if !enc.HasClassifier() {
		return nil, fmt.Errorf("rerank: %s has no classification head", dir)
	}
	if n := enc.Config().NumLabels; n != 1 {
		return nil, fmt.Errorf("rerank: %s has %d outputs, want 1 (a cross-encoder)", dir, n)
	}
	tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("rerank: tokenizer: %w", err)
	}
	tok = tok.WithTruncation(&tokenize.Truncation{MaxLength: enc.MaxTokens()})
	return &Reranker{enc: enc, tok: tok, dir: dir}, nil
}

// Dir returns the directory the model was loaded from.
func (r *Reranker) Dir() string { return r.dir }

// batch is the number of pairs run through the model at once.
const batch = 8

// Score returns one relevance score per passage, in the order of passages.
// The pair is encoded as query and passage, so the score depends only on
// that pair, not on the other passages. A longer passage is truncated to
// the model's maximum length. An empty list gives an empty result.
func (r *Reranker) Score(ctx context.Context, query string, passages []string) ([]float32, error) {
	var scores []float32
	err := stats.Time(stats.OpRerank, len(passages), func() error {
		var err error
		scores, err = r.score(ctx, query, passages)
		return err
	})
	return scores, err
}

func (r *Reranker) score(ctx context.Context, query string, passages []string) ([]float32, error) {
	scores := make([]float32, 0, len(passages))
	for start := 0; start < len(passages); start += batch {
		part := passages[start:min(start+batch, len(passages))]
		inputs := make([]encoder.Input, len(part))
		for i, p := range part {
			e, err := r.tok.EncodePair(query, p)
			if err != nil {
				return nil, fmt.Errorf("rerank: passage %d: %w", start+i, err)
			}
			inputs[i] = encoder.Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
		}
		logits, err := r.enc.Classify(ctx, inputs)
		if err != nil {
			return nil, fmt.Errorf("rerank: %w", err)
		}
		for _, l := range logits {
			scores = append(scores, l[0])
		}
	}
	return scores, nil
}
