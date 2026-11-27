package encoder

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// Errors returned by Load. Callers match them with errors.Is (API-003).
var (
	// ErrUnsupportedArchitecture means config.json names an architecture or
	// option this package does not implement (ENC-003).
	ErrUnsupportedArchitecture = errors.New("encoder: unsupported architecture")
	// ErrCorruptFile means a model file is malformed or inconsistent with
	// the configuration (ENC-011).
	ErrCorruptFile = errors.New("encoder: corrupt model file")
)

// Architecture is the transformer family of a model.
type Architecture int

// Supported architectures.
const (
	BERT       Architecture = iota // BertModel (ENC-001)
	XLMRoberta                     // XLMRobertaModel (ENC-002)
)

func (a Architecture) String() string {
	switch a {
	case BERT:
		return "bert"
	case XLMRoberta:
		return "xlm-roberta"
	}
	return fmt.Sprintf("Architecture(%d)", int(a))
}

// Activation is the feed-forward activation function.
type Activation int

// Supported activations (ENC-003).
const (
	GELU     Activation = iota // exact, with erf
	GELUTanh                   // tanh approximation (gelu_new, gelu_pytorch_tanh)
	ReLU
)

// Config holds the values of config.json that the forward pass needs.
type Config struct {
	Architecture  Architecture
	VocabSize     int
	Hidden        int
	Layers        int
	Heads         int
	Intermediate  int
	Activation    Activation
	LayerNormEps  float64
	MaxPositions  int
	TypeVocabSize int
	PadTokenID    int
}

// LoadConfig reads and validates config.json in dir.
func LoadConfig(dir string) (Config, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Config{}, err
	}
	return ParseConfig(data)
}

// ParseConfig parses the contents of a Hugging Face config.json. Values the
// forward pass does not support produce ErrUnsupportedArchitecture with the
// name of the value (ENC-003).
func ParseConfig(data []byte) (Config, error) {
	var v struct {
		ModelType             string   `json:"model_type"`
		Architectures         []string `json:"architectures"`
		VocabSize             int      `json:"vocab_size"`
		HiddenSize            int      `json:"hidden_size"`
		NumHiddenLayers       int      `json:"num_hidden_layers"`
		NumAttentionHeads     int      `json:"num_attention_heads"`
		IntermediateSize      int      `json:"intermediate_size"`
		HiddenAct             string   `json:"hidden_act"`
		LayerNormEps          float64  `json:"layer_norm_eps"`
		MaxPositionEmbeddings int      `json:"max_position_embeddings"`
		TypeVocabSize         int      `json:"type_vocab_size"`
		PadTokenID            int      `json:"pad_token_id"`
		PositionEmbeddingType *string  `json:"position_embedding_type"`
		IsDecoder             bool     `json:"is_decoder"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return Config{}, fmt.Errorf("%w: config.json: %v", ErrCorruptFile, err)
	}
	c := Config{
		VocabSize:     v.VocabSize,
		Hidden:        v.HiddenSize,
		Layers:        v.NumHiddenLayers,
		Heads:         v.NumAttentionHeads,
		Intermediate:  v.IntermediateSize,
		LayerNormEps:  v.LayerNormEps,
		MaxPositions:  v.MaxPositionEmbeddings,
		TypeVocabSize: v.TypeVocabSize,
		PadTokenID:    v.PadTokenID,
	}
	switch v.ModelType {
	case "bert":
		c.Architecture = BERT
	case "xlm-roberta":
		c.Architecture = XLMRoberta
	default:
		return Config{}, fmt.Errorf("%w: model_type %q", ErrUnsupportedArchitecture, v.ModelType)
	}
	switch v.HiddenAct {
	case "gelu":
		c.Activation = GELU
	case "gelu_new", "gelu_pytorch_tanh":
		c.Activation = GELUTanh
	case "relu":
		c.Activation = ReLU
	default:
		return Config{}, fmt.Errorf("%w: hidden_act %q", ErrUnsupportedArchitecture, v.HiddenAct)
	}
	if v.PositionEmbeddingType != nil && *v.PositionEmbeddingType != "absolute" {
		return Config{}, fmt.Errorf("%w: position_embedding_type %q", ErrUnsupportedArchitecture, *v.PositionEmbeddingType)
	}
	if v.IsDecoder {
		return Config{}, fmt.Errorf("%w: is_decoder", ErrUnsupportedArchitecture)
	}
	if c.LayerNormEps == 0 {
		c.LayerNormEps = 1e-12
	}
	switch {
	case c.VocabSize <= 0, c.Hidden <= 0, c.Layers <= 0, c.Heads <= 0, c.Intermediate <= 0,
		c.MaxPositions <= 0, c.TypeVocabSize < 0:
		return Config{}, fmt.Errorf("%w: config.json has non-positive sizes", ErrCorruptFile)
	case c.Hidden%c.Heads != 0:
		return Config{}, fmt.Errorf("%w: hidden_size %d not divisible by %d heads", ErrCorruptFile, c.Hidden, c.Heads)
	case c.Hidden > 1<<16, c.Intermediate > 1<<18, c.Layers > 256, c.VocabSize > 1<<24, c.MaxPositions > 1<<20:
		return Config{}, fmt.Errorf("%w: config.json sizes are implausibly large", ErrCorruptFile)
	}
	if c.TypeVocabSize == 0 {
		c.TypeVocabSize = 1
	}
	return c, nil
}

// MaxInputTokens returns the longest token sequence the position embeddings
// allow. XLM-R reserves padding_idx + 1 positions.
func (c Config) MaxInputTokens() int {
	if c.Architecture == XLMRoberta {
		return c.MaxPositions - c.PadTokenID - 1
	}
	return c.MaxPositions
}
