package encoder

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

// DeBERTa-v2 (DeBERTa-v3 checkpoints) differs from BERT in three places
// (ADR-019):
//
//   - The embeddings are the word embeddings alone, then LayerNorm: no
//     absolute positions (position_biased_input = false) and no token types
//     (type_vocab_size = 0).
//   - Attention is disentangled: besides content-to-content scores, every
//     query attends to the relative position of the key (c2p) and every key
//     to the relative position of the query (p2c). Relative distances are
//     mapped to logarithmic buckets; the bucket embeddings are layer-normed
//     once and projected with the query and key weights of each layer
//     (share_att_key).
//   - Sequence classification uses a pooler (dense + activation on the first
//     token) and a linear classifier.
//
// The implementation follows transformers 4.46.3, modeling_deberta_v2.py.

// debertaFields are the config.json values that only DeBERTa-v2 uses.
type debertaFields struct {
	relativeAttention   bool
	positionBuckets     int
	maxRelative         int
	posAttType          json.RawMessage
	shareAttKey         bool
	normRelEbd          string
	positionBiasedInput *bool
	embeddingSize       int
	convKernelSize      int
	attentionHeadSize   int
	poolerHiddenSize    int
}

// parseDeberta validates the DeBERTa-v2 options. Only the variant of
// DeBERTa-v3 is supported: relative attention with log buckets, c2p and p2c
// with shared keys, layer-normed relative embeddings, no absolute positions,
// no convolution layer (ENC-003: anything else is rejected by name).
func parseDeberta(c *Config, f debertaFields) error {
	unsupported := func(format string, args ...any) error {
		return fmt.Errorf("%w: deberta-v2 "+format, append([]any{ErrUnsupportedArchitecture}, args...)...)
	}
	var att []string
	switch {
	case len(f.posAttType) == 0 || string(f.posAttType) == "null":
	case f.posAttType[0] == '"':
		// Older configs write "p2c|c2p".
		var s string
		if err := json.Unmarshal(f.posAttType, &s); err != nil {
			return fmt.Errorf("%w: pos_att_type: %v", ErrCorruptFile, err)
		}
		att = append(att, splitTrim(s, '|')...)
	default:
		if err := json.Unmarshal(f.posAttType, &att); err != nil {
			return fmt.Errorf("%w: pos_att_type: %v", ErrCorruptFile, err)
		}
	}
	slices.Sort(att)
	switch {
	case !f.relativeAttention:
		return unsupported("without relative_attention")
	case f.positionBuckets <= 0:
		return unsupported("without position_buckets")
	case !slices.Equal(att, []string{"c2p", "p2c"}):
		return unsupported("pos_att_type %v (supported: c2p and p2c)", att)
	case !f.shareAttKey:
		return unsupported("without share_att_key")
	case !slices.Contains(splitTrim(f.normRelEbd, '|'), "layer_norm"):
		return unsupported("norm_rel_ebd %q (supported: layer_norm)", f.normRelEbd)
	case f.positionBiasedInput == nil || *f.positionBiasedInput:
		return unsupported("with absolute positions (position_biased_input)")
	case f.embeddingSize != 0 && f.embeddingSize != c.Hidden:
		return unsupported("embedding_size %d != hidden_size %d", f.embeddingSize, c.Hidden)
	case f.convKernelSize > 0:
		return unsupported("with conv_kernel_size %d", f.convKernelSize)
	case f.attentionHeadSize != 0 && f.attentionHeadSize*c.Heads != c.Hidden:
		return unsupported("attention_head_size %d", f.attentionHeadSize)
	case f.poolerHiddenSize != 0 && f.poolerHiddenSize != c.Hidden:
		return unsupported("pooler_hidden_size %d != hidden_size %d", f.poolerHiddenSize, c.Hidden)
	case c.TypeVocabSize != 0:
		return unsupported("with token type embeddings")
	}
	c.PositionBuckets = f.positionBuckets
	c.MaxRelative = f.maxRelative
	if c.MaxRelative < 1 {
		c.MaxRelative = c.MaxPositions
	}
	if c.PositionBuckets > 1<<16 || c.MaxRelative > 1<<20 {
		return fmt.Errorf("%w: config.json sizes are implausibly large", ErrCorruptFile)
	}
	return nil
}

func splitTrim(s string, sep byte) []string {
	var out []string
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == sep {
			p := s[start:i]
			for len(p) > 0 && p[0] == ' ' {
				p = p[1:]
			}
			for len(p) > 0 && p[len(p)-1] == ' ' {
				p = p[:len(p)-1]
			}
			if p != "" {
				out = append(out, lower(p))
			}
			start = i + 1
		}
	}
	return out
}

func lower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if 'A' <= c && c <= 'Z' {
			b[i] = c + 'a' - 'A'
		}
	}
	return string(b)
}

// relativeBuckets returns bucket(d) for d = 0 … n-1, the bucket of the
// relative distance i - j = d (make_log_bucket_position). Distances below
// half the bucket count map to themselves, larger ones logarithmically up
// to maxRel. bucket(-d) = -bucket(d). The arithmetic is float32 like the
// PyTorch implementation, so bucket boundaries agree exactly.
func relativeBuckets(buckets, maxRel, n int) []int32 {
	mid := buckets / 2
	out := make([]int32, n)
	logMax := float32(math.Log(float64(float32(maxRel-1) / float32(mid))))
	for d := range n {
		if d <= mid {
			out[d] = int32(d)
			continue
		}
		ratio := float32(d) / float32(mid)
		l := float32(math.Log(float64(ratio))) / logMax * float32(mid-1)
		out[d] = int32(math.Ceil(float64(l))) + int32(mid)
	}
	return out
}

// relIndex returns the row of the projected relative embeddings for the
// query at i and the key at j: clamp(bucket(i-j) + span, 0, 2·span-1). The
// same row serves c2p and p2c, because bucket is odd: p2c uses
// -bucket(j-i) = bucket(i-j).
func relIndex(table []int32, span, i, j int) int {
	d := i - j
	var b int
	if d >= 0 {
		b = int(table[d])
	} else {
		b = -int(table[-d])
	}
	return min(max(b+span, 0), 2*span-1)
}

// prepareRelative layer-norms the relative embeddings and projects them
// with the query and key weights of every layer (share_att_key). The
// results are constants of the model; computing them once at load time
// saves two [2·span, H]×[H, H] products per layer and call. They are
// derived from the stored weights, also when those are int8, so a model
// computes the same after Save and Load.
func (w *weights) prepareRelative(c Config, workers int) {
	H := c.Hidden
	span := c.PositionBuckets
	rows := 2 * span
	dh := H / c.Heads
	rel := make([]float32, rows*H)
	layerNorm(rel, w.relEmb[:rows*H], w.relLnG, w.relLnB, H, c.LayerNormEps)
	qk := make([]float32, rows*3*H)
	for i := range w.layers {
		l := &w.layers[i]
		l.qkv.apply(qk, rel, rows, workers)
		l.posQ, l.posK = make([]float32, rows*H), make([]float32, rows*H)
		for h := range c.Heads {
			for r := range rows {
				dst := (h*rows + r) * dh
				copy(l.posQ[dst:dst+dh], qk[r*3*H+h*dh:])
				copy(l.posK[dst:dst+dh], qk[r*3*H+H+h*dh:])
			}
		}
	}
	w.buckets = relativeBuckets(c.PositionBuckets, c.MaxRelative, c.MaxInputTokens())
}
