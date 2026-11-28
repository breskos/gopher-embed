package encoder

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/breskos/gopher-embed/internal/safetensors"
)

// Pooling turns the token states of a text into one sentence vector
// (ENC-021).
type Pooling int

// Supported pooling modes of sentence-transformers.
const (
	PoolMean        Pooling = iota // mean over all tokens
	PoolCLS                        // the first token
	PoolMax                        // component-wise maximum
	PoolMeanSqrtLen                // sum divided by sqrt(token count)
)

func (p Pooling) String() string {
	return [...]string{"mean", "cls", "max", "mean_sqrt_len"}[p]
}

// Model is a loaded transformer encoder. It is immutable and safe for
// concurrent use.
type Model struct {
	cfg       Config
	w         *weights
	quant     string
	pooling   Pooling
	normalize bool
	maxTokens int
	workers   int
	labels    []string // classifier labels (id2label), if any
	spaces    *spaces  // reused working memory (NFA-013)
	noMmap    bool
}

// Option configures Load.
type Option func(*Model)

// WithWorkers sets the number of goroutines for one Embed call; n < 1 means
// runtime.GOMAXPROCS(0) (default). Results do not depend on it (ENC-024).
func WithWorkers(n int) Option { return func(m *Model) { m.workers = n } }

// WithPooling overrides the pooling from the sentence-transformers files.
func WithPooling(p Pooling) Option { return func(m *Model) { m.pooling = p } }

// WithNormalize overrides whether embeddings are L2-normalized (ENC-022).
func WithNormalize(on bool) Option { return func(m *Model) { m.normalize = on } }

// WithoutMemoryMap reads model.gemb into memory instead of mapping it
// (ENC-013). Mapping is the default where the operating system supports
// it; it shares the file with the page cache and loads faster.
func WithoutMemoryMap() Option { return func(m *Model) { m.noMmap = true } }

// Load reads a model directory in the layout of sentence-transformers:
// config.json, model.safetensors, and optionally modules.json,
// 1_Pooling/config.json and sentence_bert_config.json, which decide pooling,
// normalization and the maximum sequence length (ENC-021, ENC-022). Without
// them, mean pooling without normalization is used.
func Load(dir string, opts ...Option) (*Model, error) {
	cfg, err := LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	probe := &Model{}
	for _, o := range opts {
		o(probe)
	}
	w, quant, err := loadModelWeights(dir, cfg, !probe.noMmap)
	if err != nil {
		return nil, err
	}
	m := &Model{cfg: cfg, w: w, quant: quant, pooling: PoolMean, maxTokens: cfg.MaxInputTokens(), spaces: &spaces{}}
	if err := m.readSentenceTransformers(dir); err != nil {
		return nil, err
	}
	if w.classifier != nil {
		if m.labels, err = loadLabels(dir, cfg.NumLabels); err != nil {
			return nil, err
		}
	}
	for _, o := range opts {
		o(m)
	}
	return m, nil
}

// loadModelWeights reads model.gemb if present (gopher-embed format, for
// example quantized), else model.safetensors.
func loadModelWeights(dir string, cfg Config, mmap bool) (*weights, string, error) {
	gemb := filepath.Join(dir, GembFile)
	if _, err := os.Stat(gemb); err == nil {
		w, q, err := loadGemb(gemb, cfg, mmap)
		if err != nil {
			return nil, "", fmt.Errorf("%s: %w", dir, err)
		}
		return w, q, nil
	}
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		if errors.Is(err, safetensors.ErrCorrupt) || errors.Is(err, safetensors.ErrUnsupported) {
			return nil, "", fmt.Errorf("%w: %v", ErrCorruptFile, err)
		}
		return nil, "", err
	}
	defer f.Close()
	w, err := loadWeights(f, cfg)
	if err != nil {
		return nil, "", fmt.Errorf("%s: %w", dir, err)
	}
	return w, Float32, nil
}

// readSentenceTransformers applies modules.json, the pooling configuration
// and sentence_bert_config.json if they exist.
func (m *Model) readSentenceTransformers(dir string) error {
	var modules []struct {
		Path string `json:"path"`
		Type string `json:"type"`
	}
	if err := readJSON(filepath.Join(dir, "modules.json"), &modules); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	for _, mod := range modules {
		switch mod.Type {
		case "sentence_transformers.models.Transformer":
		case "sentence_transformers.models.Normalize":
			m.normalize = true
		case "sentence_transformers.models.Pooling":
			var p struct {
				CLS           bool  `json:"pooling_mode_cls_token"`
				Mean          bool  `json:"pooling_mode_mean_tokens"`
				Max           bool  `json:"pooling_mode_max_tokens"`
				MeanSqrtLen   bool  `json:"pooling_mode_mean_sqrt_len_tokens"`
				Weighted      bool  `json:"pooling_mode_weightedmean_tokens"`
				LastToken     bool  `json:"pooling_mode_lasttoken"`
				IncludePrompt *bool `json:"include_prompt"`
			}
			if err := readJSON(filepath.Join(dir, mod.Path, "config.json"), &p); err != nil {
				return err
			}
			n := 0
			for _, on := range []bool{p.CLS, p.Mean, p.Max, p.MeanSqrtLen, p.Weighted, p.LastToken} {
				if on {
					n++
				}
			}
			switch {
			case n != 1 || p.Weighted || p.LastToken:
				return fmt.Errorf("%w: pooling configuration %+v (exactly one of cls, mean, max, mean_sqrt_len is supported)", ErrUnsupportedArchitecture, p)
			case p.IncludePrompt != nil && !*p.IncludePrompt:
				return fmt.Errorf("%w: pooling with include_prompt=false", ErrUnsupportedArchitecture)
			case p.CLS:
				m.pooling = PoolCLS
			case p.Mean:
				m.pooling = PoolMean
			case p.Max:
				m.pooling = PoolMax
			case p.MeanSqrtLen:
				m.pooling = PoolMeanSqrtLen
			}
		default:
			return fmt.Errorf("%w: sentence-transformers module %q", ErrUnsupportedArchitecture, mod.Type)
		}
	}
	var sb struct {
		MaxSeqLength int  `json:"max_seq_length"`
		DoLowerCase  bool `json:"do_lower_case"`
	}
	if err := readJSON(filepath.Join(dir, "sentence_bert_config.json"), &sb); err == nil {
		if sb.DoLowerCase {
			return fmt.Errorf("%w: sentence_bert_config do_lower_case", ErrUnsupportedArchitecture)
		}
		if sb.MaxSeqLength > 0 && sb.MaxSeqLength < m.maxTokens {
			m.maxTokens = sb.MaxSeqLength
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

func readJSON(path string, v any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, v); err != nil {
		return fmt.Errorf("%w: %s: %v", ErrCorruptFile, path, err)
	}
	return nil
}

// Config returns the model configuration.
func (m *Model) Config() Config { return m.cfg }

// Dim returns the embedding dimension.
func (m *Model) Dim() int { return m.cfg.Hidden }

// MaxTokens returns the maximum number of tokens per input, special tokens
// included (max_seq_length of sentence-transformers, else the position
// limit).
func (m *Model) MaxTokens() int { return m.maxTokens }

// Pooling returns the pooling mode.
func (m *Model) Pooling() Pooling { return m.pooling }

// Normalized reports whether embeddings are L2-normalized.
func (m *Model) Normalized() bool { return m.normalize }

// Input is one tokenized text: token IDs and, for BERT pairs, token type
// IDs (nil means all zero). There is no attention mask: inputs are never
// padded (see Embed).
type Input struct {
	IDs     []int
	TypeIDs []int
}

// ErrInput reports an invalid input: an empty, too long or out-of-vocabulary
// token sequence.
var ErrInput = errors.New("encoder: invalid input")

func (m *Model) workerCount() int {
	if m.workers < 1 {
		return runtime.GOMAXPROCS(0)
	}
	return m.workers
}

// Embed computes one sentence embedding per input. Inputs are not padded:
// the tokens of all inputs are packed into one matrix for the linear layers,
// and attention is computed per input. A text therefore gets the same
// embedding alone and in any batch, bit for bit (ENC-020, ENC-023), and the
// result does not depend on the number of workers (ENC-024). Cancellation
// is checked between layers (ENC-026).
//
// Working memory is reused across calls (NFA-013): in steady state a call
// allocates its result (one block for all vectors) and a constant amount
// for goroutines, independent of the number of tokens.
func (m *Model) Embed(ctx context.Context, inputs []Input) ([][]float32, error) {
	ws := m.getWorkspace()
	defer m.putWorkspace(ws)
	st, err := m.forward(ctx, ws, inputs, false)
	if err != nil {
		return nil, err
	}
	H := m.cfg.Hidden
	block := make([]float32, len(inputs)*H)
	ws.acc = grow(ws.acc, H)
	out := make([][]float32, len(inputs))
	for i := range inputs {
		out[i] = m.pool(block[i*H:(i+1)*H:(i+1)*H], ws.acc, st.hidden, st.offsets[i], len(inputs[i].IDs))
	}
	return out, nil
}

// HiddenStates returns the hidden states of one input after the embeddings
// (index 0) and after every layer, each [tokens][hidden] flattened. It is
// meant for debugging and layer-by-layer reference tests.
func (m *Model) HiddenStates(ctx context.Context, in Input) ([][]float32, error) {
	ws := m.getWorkspace()
	defer m.putWorkspace(ws)
	st, err := m.forward(ctx, ws, []Input{in}, true)
	if err != nil {
		return nil, err
	}
	return st.all, nil
}
