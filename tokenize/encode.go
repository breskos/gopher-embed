package tokenize

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// TruncationStrategy decides which sequence of a pair loses tokens.
type TruncationStrategy int

const (
	// LongestFirst removes tokens from the longer sequence first (default).
	LongestFirst TruncationStrategy = iota
	// OnlyFirst removes tokens only from the first sequence.
	OnlyFirst
	// OnlySecond removes tokens only from the second sequence.
	OnlySecond
)

// Truncation limits the length of an encoding, special tokens included
// (TOK-021, TOK-022). Tokens are removed from the end.
type Truncation struct {
	MaxLength int
	Strategy  TruncationStrategy
}

// Padding pads the encodings of a batch to the longest one (TOK-023), on
// the right.
type Padding struct {
	ID     int
	Token  string
	TypeID int
	// MultipleOf rounds the padded length up to a multiple, if > 0.
	MultipleOf int
}

// ErrTruncation is returned when a strategy cannot reach the maximum length,
// for example OnlySecond with a second sequence that is too short.
var ErrTruncation = errors.New("tokenize: sequence too short to truncate to the maximum length")

func parseTruncation(raw json.RawMessage) (*Truncation, error) {
	if isNull(raw) {
		return nil, nil
	}
	var v struct {
		MaxLength int    `json:"max_length"`
		Strategy  string `json:"strategy"`
		Stride    int    `json:"stride"`
		Direction string `json:"direction"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: truncation: %v", ErrCorrupt, err)
	}
	if v.Stride != 0 {
		return nil, fmt.Errorf("%w: truncation stride %d", ErrUnsupported, v.Stride)
	}
	if v.Direction != "" && v.Direction != "Right" {
		return nil, fmt.Errorf("%w: truncation direction %q", ErrUnsupported, v.Direction)
	}
	t := &Truncation{MaxLength: v.MaxLength}
	switch v.Strategy {
	case "", "LongestFirst":
	case "OnlyFirst":
		t.Strategy = OnlyFirst
	case "OnlySecond":
		t.Strategy = OnlySecond
	default:
		return nil, fmt.Errorf("%w: truncation strategy %q", ErrUnsupported, v.Strategy)
	}
	return t, nil
}

func parsePadding(raw json.RawMessage) (*Padding, error) {
	if isNull(raw) {
		return nil, nil
	}
	var v struct {
		Strategy        json.RawMessage `json:"strategy"`
		Direction       string          `json:"direction"`
		PadToMultipleOf *int            `json:"pad_to_multiple_of"`
		PadID           int             `json:"pad_id"`
		PadTypeID       int             `json:"pad_type_id"`
		PadToken        string          `json:"pad_token"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: padding: %v", ErrCorrupt, err)
	}
	if strings.TrimSpace(string(v.Strategy)) != `"BatchLongest"` {
		return nil, fmt.Errorf("%w: padding strategy %s", ErrUnsupported, v.Strategy)
	}
	if v.Direction != "" && v.Direction != "Right" {
		return nil, fmt.Errorf("%w: padding direction %q", ErrUnsupported, v.Direction)
	}
	p := &Padding{ID: v.PadID, Token: v.PadToken, TypeID: v.PadTypeID}
	if v.PadToMultipleOf != nil {
		p.MultipleOf = *v.PadToMultipleOf
	}
	return p, nil
}

// Truncation returns the truncation settings, initially those of the
// tokenizer.json file; nil means no truncation.
func (t *Tokenizer) Truncation() *Truncation {
	if t.truncation == nil {
		return nil
	}
	c := *t.truncation
	return &c
}

// Padding returns the padding settings for batches, initially those of the
// tokenizer.json file; nil means no padding.
func (t *Tokenizer) Padding() *Padding {
	if t.padding == nil {
		return nil
	}
	c := *t.padding
	return &c
}

// WithTruncation returns a copy of t that truncates with tr (nil: never).
// The original is not changed, so tokenizers stay safe to share.
func (t *Tokenizer) WithTruncation(tr *Truncation) *Tokenizer {
	c := *t
	if tr != nil {
		v := *tr
		c.truncation = &v
	} else {
		c.truncation = nil
	}
	return &c
}

// WithPadding returns a copy of t that pads batches with p (nil: never).
func (t *Tokenizer) WithPadding(p *Padding) *Tokenizer {
	c := *t
	if p != nil {
		v := *p
		c.padding = &v
	} else {
		c.padding = nil
	}
	return &c
}

// Encode tokenizes text, truncates it if configured and adds the special
// tokens of the post-processor (TOK-020, TOK-021).
func (t *Tokenizer) Encode(text string) Encoding {
	enc, _ := t.encode(text, nil)
	return enc
}

// EncodePair tokenizes a pair of texts for cross-encoders and NLI models
// (TOK-022). It fails only if the truncation strategy cannot reach the
// maximum length.
func (t *Tokenizer) EncodePair(a, b string) (Encoding, error) {
	return t.encode(a, &b)
}

func (t *Tokenizer) encode(a string, b *string) (Encoding, error) {
	ea := t.encodeSequence(a)
	var eb *Encoding
	if b != nil {
		e := t.encodeSequence(*b)
		eb = &e
	}
	if t.truncation != nil {
		added := 0
		if t.postProcessor != nil {
			added = t.postProcessor.added(eb != nil)
		}
		if err := truncatePair(&ea, eb, t.truncation.MaxLength-added, t.truncation.Strategy); err != nil {
			return Encoding{}, err
		}
	}
	if t.postProcessor == nil {
		if eb != nil {
			for i := range eb.IDs {
				ea.appendToken(eb.IDs[i], eb.Tokens[i], 1, eb.Offsets[i], eb.ByteOffsets[i], false)
			}
			ea.Truncated = ea.Truncated || eb.Truncated
		}
		return ea, nil
	}
	return t.postProcessor.apply(&ea, eb), nil
}

// truncatePair follows truncate_encodings in tokenizers.
func truncatePair(a, b *Encoding, maxLen int, strategy TruncationStrategy) error {
	maxLen = max(maxLen, 0)
	total := a.Len()
	if b != nil {
		total += b.Len()
	}
	if total <= maxLen {
		return nil
	}
	if b == nil {
		a.truncate(maxLen)
		return nil
	}
	toRemove := total - maxLen
	switch strategy {
	case LongestFirst:
		n1, n2 := a.Len(), b.Len()
		swap := n1 > n2
		if swap {
			n1, n2 = n2, n1
		}
		if n1 > maxLen {
			n2 = n1
		} else {
			n2 = max(n1, maxLen-n1)
		}
		if n1+n2 > maxLen {
			n1 = maxLen / 2
			n2 = n1 + maxLen%2
		}
		if swap {
			n1, n2 = n2, n1
		}
		a.truncate(n1)
		b.truncate(n2)
	case OnlyFirst, OnlySecond:
		target := a
		if strategy == OnlySecond {
			target = b
		}
		if target.Len() <= toRemove {
			return ErrTruncation
		}
		target.truncate(target.Len() - toRemove)
	}
	return nil
}

func (e *Encoding) truncate(n int) {
	if n >= e.Len() {
		return
	}
	n = max(n, 0)
	e.IDs = e.IDs[:n]
	e.Tokens = e.Tokens[:n]
	e.TypeIDs = e.TypeIDs[:n]
	e.AttentionMask = e.AttentionMask[:n]
	e.SpecialTokensMask = e.SpecialTokensMask[:n]
	e.Offsets = e.Offsets[:n]
	e.ByteOffsets = e.ByteOffsets[:n]
	e.Truncated = true
}

// EncodeBatch encodes several texts and pads them to the longest encoding
// if padding is configured (TOK-023).
func (t *Tokenizer) EncodeBatch(texts []string) []Encoding {
	out := make([]Encoding, len(texts))
	for i, s := range texts {
		out[i] = t.Encode(s)
	}
	if t.padding != nil {
		PadBatch(out, *t.padding)
	}
	return out
}

// PadBatch pads every encoding on the right to the length of the longest
// one. Padded positions have attention mask 0 and offset {0, 0}.
func PadBatch(encs []Encoding, p Padding) {
	longest := 0
	for i := range encs {
		longest = max(longest, encs[i].Len())
	}
	if p.MultipleOf > 0 && longest%p.MultipleOf != 0 {
		longest += p.MultipleOf - longest%p.MultipleOf
	}
	for i := range encs {
		e := &encs[i]
		for e.Len() < longest {
			e.appendToken(p.ID, p.Token, p.TypeID, Offset{}, Offset{}, true)
			e.AttentionMask[len(e.AttentionMask)-1] = 0
		}
	}
}

// Count returns the number of model tokens of text, without special tokens
// and without truncation (TOK-024). It runs normalization, pre-tokenization
// and the model, but builds no encoding.
func (t *Tokenizer) Count(text string) int {
	runes, _ := decodeText(text)
	n := 0
	for _, seg := range t.splitAdded(runes) {
		if seg.added != nil {
			n++
			continue
		}
		ns := newNormString(append([]rune(nil), runes[seg.start:seg.end]...), seg.start)
		if t.normalizer != nil {
			t.normalizer.normalize(ns)
		}
		splits := []*normString{ns}
		if t.preTokenizer != nil {
			splits = t.preTokenizer.preTokenize(splits)
		}
		for _, sp := range splits {
			n += len(t.model.tokenize(sp.runes))
		}
	}
	return n
}
