package embed

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"sort"
	"time"

	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/stats"
	"github.com/breskos/gopher-embed/tokenize"
)

// Errors of this package; they are the same values as in the packages that
// produce them, so errors.Is works with either (API-003, ADR-005).
var (
	ErrUnsupportedArchitecture = encoder.ErrUnsupportedArchitecture
	ErrCorruptFile             = encoder.ErrCorruptFile
	// ErrModelMismatch means the manifest does not describe the model files
	// next to it.
	ErrModelMismatch = errors.New("embed: manifest does not match the model files")
	// ErrUnknownRole means the model package defines no prefix for a custom
	// role.
	ErrUnknownRole = errors.New("embed: unknown role")
)

// DefaultModel is the default model of gopher-embed (OFE-01, ADR-009):
// multilingual-e5-small at a pinned revision. `gopher-embed fetch` without
// arguments downloads it.
var DefaultModel = Source{
	Repo:     "intfloat/multilingual-e5-small",
	Revision: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
}

// Role says whether a text is embedded as a search query or as a document
// (ENC-030). The model package decides which prefix each role gets, so
// callers never handle prefixes themselves.
type Role string

// Standard roles. A package may define further roles in its manifest
// prefixes (ENC-031); use Role("name") for them.
const (
	Query   Role = "query"
	Passage Role = "passage"
)

// Embedder is the interface consumers depend on, so the implementation can
// be replaced, for example by a remote service (API-002).
type Embedder interface {
	Embed(ctx context.Context, texts []string, role Role) ([][]float32, error)
	Dim() int
	ModelID() string
	MaxTokens() int
}

// LongText decides what happens to texts with more tokens than the model
// accepts (ENC-027).
type LongText struct {
	// Chunk splits long texts into overlapping windows and averages their
	// embeddings. When false (the default), long texts are truncated.
	Chunk bool
	// Size is the window length in tokens without special tokens and
	// prefix; 0 means as long as the model allows.
	Size int
	// Overlap is the number of tokens shared by neighbouring windows.
	Overlap int
}

// Model is a loaded model package. It is immutable and safe for concurrent
// use; several models can be loaded at the same time (API-004).
type Model struct {
	manifest Manifest
	tok      *tokenize.Tokenizer // truncates to MaxTokens
	full     *tokenize.Tokenizer // no truncation, for chunking
	enc      *encoder.Model
	log      *slog.Logger
	long     LongText
	maxBatch int
}

var _ Embedder = (*Model)(nil)

// Option configures Load.
type Option func(*options)

type options struct {
	logger   *slog.Logger
	long     LongText
	workers  int
	maxBatch int
}

// WithLogger enables logging; by default the package is silent (API-005).
func WithLogger(l *slog.Logger) Option { return func(o *options) { o.logger = l } }

// WithLongText sets how texts longer than MaxTokens are handled.
func WithLongText(l LongText) Option { return func(o *options) { o.long = l } }

// WithWorkers sets the number of goroutines per call; < 1 means all CPUs.
func WithWorkers(n int) Option { return func(o *options) { o.workers = n } }

// WithMaxBatchTokens limits how many tokens are computed in one forward
// pass, which bounds memory; default 8192.
func WithMaxBatchTokens(n int) Option { return func(o *options) { o.maxBatch = n } }

// Load reads a model package: weights, config.json, the tokenizer
// (tokenizer.json, or sentencepiece.bpe.model or vocab.txt, see
// tokenize.LoadDir), the sentence-transformers files and manifest.json. Checksums of all files are
// verified (API-012), and the manifest must agree with the model files.
func Load(dir string, opts ...Option) (*Model, error) {
	o := options{logger: slog.New(slog.DiscardHandler), maxBatch: 8192}
	for _, f := range opts {
		f(&o)
	}
	start := time.Now()
	man, err := ReadManifest(dir)
	if err != nil {
		return nil, err
	}
	if err := man.VerifyFiles(dir); err != nil {
		return nil, err
	}
	enc, err := encoder.Load(dir, encoder.WithWorkers(o.workers))
	if err != nil {
		return nil, err
	}
	tok, err := tokenize.LoadDir(dir)
	if err != nil {
		return nil, err
	}
	switch {
	case man.Dimension != enc.Dim():
		return nil, fmt.Errorf("%w: dimension %d, model has %d", ErrModelMismatch, man.Dimension, enc.Dim())
	case man.MaxTokens != enc.MaxTokens():
		return nil, fmt.Errorf("%w: max_tokens %d, model allows %d", ErrModelMismatch, man.MaxTokens, enc.MaxTokens())
	case man.Pooling != enc.Pooling().String():
		return nil, fmt.Errorf("%w: pooling %q, model uses %q", ErrModelMismatch, man.Pooling, enc.Pooling())
	case man.Normalize != enc.Normalized():
		return nil, fmt.Errorf("%w: normalize %v, model %v", ErrModelMismatch, man.Normalize, enc.Normalized())
	case man.Quantization != enc.Quantization():
		return nil, fmt.Errorf("%w: quantization %q, model is %q", ErrModelMismatch, man.Quantization, enc.Quantization())
	case man.Architecture != enc.Config().Architecture.String():
		return nil, fmt.Errorf("%w: architecture %q, model is %q", ErrModelMismatch, man.Architecture, enc.Config().Architecture)
	}
	if o.long.Size < 0 || o.long.Overlap < 0 || (o.long.Size > 0 && o.long.Overlap >= o.long.Size) {
		return nil, fmt.Errorf("embed: invalid LongText %+v", o.long)
	}
	m := &Model{
		manifest: man,
		tok:      tok.WithTruncation(&tokenize.Truncation{MaxLength: enc.MaxTokens()}),
		full:     tok.WithTruncation(nil),
		enc:      enc,
		log:      o.logger,
		long:     o.long,
		maxBatch: max(o.maxBatch, enc.MaxTokens()),
	}
	m.log.Debug("model loaded", "id", man.ID, "dim", man.Dimension, "duration", time.Since(start))
	return m, nil
}

// Manifest returns the manifest of the package.
func (m *Model) Manifest() Manifest { return m.manifest }

// Dim returns the embedding dimension.
func (m *Model) Dim() int { return m.manifest.Dimension }

// ModelID returns the model ID from the manifest (LP-5, API-013).
func (m *Model) ModelID() string { return m.manifest.ID }

// MaxTokens returns the maximum input length in tokens, special tokens and
// prefix included.
func (m *Model) MaxTokens() int { return m.enc.MaxTokens() }

// Tokenizer returns the tokenizer of the model, truncating to MaxTokens.
func (m *Model) Tokenizer() *tokenize.Tokenizer { return m.tok }

func (m *Model) prefix(role Role) (string, error) {
	p, ok := m.manifest.Prefixes[string(role)]
	if !ok && role != Query && role != Passage {
		return "", fmt.Errorf("%w: %q", ErrUnknownRole, role)
	}
	return p, nil
}

// prepare builds the text the tokenizer sees, exactly as
// sentence-transformers does: prefix + text, stripped like Python's
// str.strip().
func prepare(prefix, text string) string {
	return tokenize.TrimSpacePython(prefix + text)
}

// EmbedOne embeds a single text.
func (m *Model) EmbedOne(ctx context.Context, text string, role Role) ([]float32, error) {
	v, err := m.Embed(ctx, []string{text}, role)
	if err != nil {
		return nil, err
	}
	return v[0], nil
}

// Embed embeds texts in the given role. The result has the order of the
// input. Texts are processed in batches of similar length (ENC-023); the
// embedding of a text does not depend on the batch it is in (ENC-020).
func (m *Model) Embed(ctx context.Context, texts []string, role Role) ([][]float32, error) {
	var out [][]float32
	err := stats.Time(stats.OpEmbed, len(texts), func() error {
		var err error
		out, err = m.embed(ctx, texts, role)
		return err
	})
	return out, err
}

func (m *Model) embed(ctx context.Context, texts []string, role Role) ([][]float32, error) {
	prefix, err := m.prefix(role)
	if err != nil {
		return nil, err
	}
	if !m.long.Chunk {
		inputs := make([]encoder.Input, len(texts))
		for i, t := range texts {
			e := m.tok.Encode(prepare(prefix, t))
			inputs[i] = encoder.Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
		}
		return m.embedInputs(ctx, inputs)
	}
	out := make([][]float32, len(texts))
	for i, t := range texts {
		chunks, err := m.EmbedChunks(ctx, t, role)
		if err != nil {
			return nil, err
		}
		out[i] = m.average(chunks)
	}
	return out, nil
}

// EmbedDocuments embeds texts in the Passage role. It makes Model an
// index.Encoder for index.Rebuild (IDX-043).
func (m *Model) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	return m.Embed(ctx, texts, Passage)
}

// embedInputs runs the encoder in batches of at most maxBatch tokens,
// sorted by length, and restores the input order.
func (m *Model) embedInputs(ctx context.Context, inputs []encoder.Input) ([][]float32, error) {
	order := make([]int, len(inputs))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return len(inputs[order[a]].IDs) < len(inputs[order[b]].IDs) })
	out := make([][]float32, len(inputs))
	for start := 0; start < len(order); {
		end, tokens := start, 0
		for end < len(order) && (end == start || tokens+len(inputs[order[end]].IDs) <= m.maxBatch) {
			tokens += len(inputs[order[end]].IDs)
			end++
		}
		batch := make([]encoder.Input, 0, end-start)
		for _, i := range order[start:end] {
			batch = append(batch, inputs[i])
		}
		vecs, err := m.enc.Embed(ctx, batch)
		if err != nil {
			return nil, err
		}
		for k, i := range order[start:end] {
			out[i] = vecs[k]
		}
		start = end
	}
	return out, nil
}

// Chunk is one window of a long text with its embedding.
type Chunk struct {
	// Start and End are byte offsets of the window in the original text.
	Start, End int
	Text       string
	// Tokens is the number of model tokens in the window.
	Tokens    int
	Embedding []float32
}

// EmbedChunks splits text into overlapping windows that fit the model and
// embeds each one (ENC-027). Windows are cut at token boundaries and mapped
// back to the original text, so every window is embedded exactly like a
// text of its own, prefix included. A text that fits returns one chunk.
func (m *Model) EmbedChunks(ctx context.Context, text string, role Role) ([]Chunk, error) {
	prefix, err := m.prefix(role)
	if err != nil {
		return nil, err
	}
	enc := m.full.Encode(text)
	var body []int // indices of model tokens
	for i, s := range enc.SpecialTokensMask {
		if s == 0 {
			body = append(body, i)
		}
	}
	special := enc.Len() - len(body)
	prefixTokens := m.full.Count(prefix)
	size := m.MaxTokens() - special - prefixTokens
	if m.long.Size > 0 {
		size = min(size, m.long.Size)
	}
	if size <= 0 {
		return nil, fmt.Errorf("embed: prefix %q leaves no room for text", prefix)
	}
	overlap := min(m.long.Overlap, size-1)
	var windows [][2]int
	if len(body) <= size {
		windows = [][2]int{{0, len(text)}}
	} else {
		for s := 0; ; s += size - overlap {
			e := min(s+size, len(body))
			windows = append(windows, [2]int{enc.ByteOffsets[body[s]].Start, enc.ByteOffsets[body[e-1]].End})
			if e == len(body) {
				break
			}
		}
	}
	inputs := make([]encoder.Input, len(windows))
	chunks := make([]Chunk, len(windows))
	for i, w := range windows {
		part := text[w[0]:w[1]]
		e := m.tok.Encode(prepare(prefix, part))
		inputs[i] = encoder.Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
		chunks[i] = Chunk{Start: w[0], End: w[1], Text: part, Tokens: e.Len() - special}
	}
	vecs, err := m.embedInputs(ctx, inputs)
	if err != nil {
		return nil, err
	}
	for i := range chunks {
		chunks[i].Embedding = vecs[i]
	}
	return chunks, nil
}

// average returns the mean of the chunk embeddings, normalized again if the
// model normalizes.
func (m *Model) average(chunks []Chunk) []float32 {
	if len(chunks) == 1 {
		return chunks[0].Embedding
	}
	acc := make([]float64, m.Dim())
	for _, c := range chunks {
		for k, v := range c.Embedding {
			acc[k] += float64(v)
		}
	}
	out := make([]float32, len(acc))
	var norm float64
	for k := range acc {
		acc[k] /= float64(len(chunks))
		norm += acc[k] * acc[k]
	}
	scale := 1.0
	if m.manifest.Normalize && norm > 0 {
		scale = 1 / math.Sqrt(norm)
	}
	for k := range acc {
		out[k] = float32(acc[k] * scale)
	}
	return out
}
