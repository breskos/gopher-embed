package tokenize

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
)

// Errors returned when loading a tokenizer. Callers match them with
// errors.Is.
var (
	// ErrUnsupported means the file uses a component or option this package
	// does not implement. The error message names it (TOK-001).
	ErrUnsupported = errors.New("tokenize: unsupported")
	// ErrCorrupt means the file is not a valid tokenizer description.
	ErrCorrupt = errors.New("tokenize: corrupt tokenizer file")
)

// Offset is a half-open range [Start, End) in the input text.
type Offset struct {
	Start, End int
}

// Encoding is the result of tokenizing one text (TOK-020).
type Encoding struct {
	IDs           []int
	Tokens        []string
	TypeIDs       []int
	AttentionMask []int
	// SpecialTokensMask is 1 for tokens added by the post-processor.
	SpecialTokensMask []int
	// Offsets are rune (code point) offsets into the input text. Special
	// tokens have the empty offset {0, 0}. Every invalid UTF-8 sequence
	// counts as one rune (U+FFFD), as in the Python reference (TOK-032).
	Offsets []Offset
	// ByteOffsets are the same ranges as byte offsets into the input text.
	ByteOffsets []Offset
	// Truncated reports whether tokens were dropped to fit a maximum length.
	Truncated bool
}

// reserve allocates room for n tokens in empty slices.
func (e *Encoding) reserve(n int) {
	e.IDs = make([]int, 0, n)
	e.Tokens = make([]string, 0, n)
	e.TypeIDs = make([]int, 0, n)
	e.AttentionMask = make([]int, 0, n)
	e.SpecialTokensMask = make([]int, 0, n)
	e.Offsets = make([]Offset, 0, n)
	e.ByteOffsets = make([]Offset, 0, n)
}

// Len returns the number of tokens.
func (e Encoding) Len() int { return len(e.IDs) }

func (e *Encoding) appendToken(id int, tok string, typeID int, off, boff Offset, special bool) {
	e.IDs = append(e.IDs, id)
	e.Tokens = append(e.Tokens, tok)
	e.TypeIDs = append(e.TypeIDs, typeID)
	e.AttentionMask = append(e.AttentionMask, 1)
	s := 0
	if special {
		s = 1
	}
	e.SpecialTokensMask = append(e.SpecialTokensMask, s)
	e.Offsets = append(e.Offsets, off)
	e.ByteOffsets = append(e.ByteOffsets, boff)
}

// AddedToken is an entry of the added vocabulary (special tokens such as
// <s> or [CLS] and user-added tokens).
type AddedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

// Tokenizer converts text into token IDs exactly like the Hugging Face
// tokenizer described by the same tokenizer.json. It is immutable after
// loading and safe for concurrent use (TOK-041).
type Tokenizer struct {
	normalizer    normalizer
	preTokenizer  preTokenizer
	model         model
	postProcessor *postProcessor
	decoder       decoder
	added         []AddedToken
	addedByID     map[int]string
	specialIDs    map[int]bool
	truncation    *Truncation
	padding       *Padding
}

// Load reads a tokenizer.json file.
func Load(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, err := FromJSON(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return t, nil
}

// FromJSON parses the contents of a tokenizer.json file. Components that are
// not supported produce an error that wraps ErrUnsupported and names the
// component; they are never silently ignored (TOK-001).
func FromJSON(data []byte) (*Tokenizer, error) {
	var f struct {
		AddedTokens   []AddedToken    `json:"added_tokens"`
		Normalizer    json.RawMessage `json:"normalizer"`
		PreTokenizer  json.RawMessage `json:"pre_tokenizer"`
		PostProcessor json.RawMessage `json:"post_processor"`
		Decoder       json.RawMessage `json:"decoder"`
		Truncation    json.RawMessage `json:"truncation"`
		Padding       json.RawMessage `json:"padding"`
		Model         json.RawMessage `json:"model"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	t := &Tokenizer{added: f.AddedTokens, addedByID: map[int]string{}, specialIDs: map[int]bool{}}
	var err error
	if t.normalizer, err = parseNormalizer(f.Normalizer); err != nil {
		return nil, err
	}
	if t.preTokenizer, err = parsePreTokenizer(f.PreTokenizer); err != nil {
		return nil, err
	}
	if t.postProcessor, err = parsePostProcessor(f.PostProcessor); err != nil {
		return nil, err
	}
	if t.decoder, err = parseDecoder(f.Decoder); err != nil {
		return nil, err
	}
	if t.truncation, err = parseTruncation(f.Truncation); err != nil {
		return nil, err
	}
	if t.padding, err = parsePadding(f.Padding); err != nil {
		return nil, err
	}
	if isNull(f.Model) {
		return nil, fmt.Errorf("%w: no model", ErrCorrupt)
	}
	typ, err := modelType(f.Model)
	if err != nil {
		return nil, err
	}
	switch typ {
	case "Unigram":
		if t.model, err = parseUnigram(f.Model); err != nil {
			return nil, err
		}
	case "WordPiece":
		if t.model, err = parseWordPiece(f.Model); err != nil {
			return nil, err
		}
	case "BPE":
		if t.model, err = parseBPE(f.Model); err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("%w: model %q", ErrUnsupported, typ)
	}
	for _, a := range t.added {
		if a.Content == "" {
			return nil, fmt.Errorf("%w: empty added token %d", ErrCorrupt, a.ID)
		}
		if a.Normalized || a.SingleWord {
			// Not needed by the supported models yet; refuse instead of
			// guessing the matching rules.
			if !a.Special || a.SingleWord {
				return nil, fmt.Errorf("%w: added token %q with normalized=%v single_word=%v", ErrUnsupported, a.Content, a.Normalized, a.SingleWord)
			}
		}
		t.addedByID[a.ID] = a.Content
		if a.Special {
			t.specialIDs[a.ID] = true
		}
	}

	return t, nil
}

// encodeSequence tokenizes one text without special tokens.
func (t *Tokenizer) encodeSequence(text string) Encoding {
	runes, byteOff := decodeText(text)
	var enc Encoding
	// Most tokens cover several characters; this avoids regrowing the
	// slices for typical text.
	enc.reserve(len(runes)/3 + 4)
	for _, seg := range t.splitAdded(runes) {
		if seg.added != nil {
			off := Offset{seg.start, seg.end}
			// The token text includes white space taken by lstrip/rstrip,
			// as in tokenizers.
			enc.appendToken(seg.added.ID, string(runes[seg.start:seg.end]), 0, off, Offset{byteOff[off.Start], byteOff[off.End]}, false)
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
			for _, tok := range t.model.tokenize(sp.runes) {
				o := sp.original(tok.start, tok.end)
				off := Offset{o.start, o.end}
				enc.appendToken(tok.id, tok.value, 0, off, Offset{byteOff[o.start], byteOff[o.end]}, false)
			}
		}
	}
	return enc
}

type segment struct {
	start, end int
	added      *AddedToken
}

// splitAdded splits the input at occurrences of special added tokens, which
// are matched on the raw text before normalization. Among tokens starting
// at the same position the longest wins. lstrip/rstrip extend the match over
// adjacent white space.
func (t *Tokenizer) splitAdded(rs []rune) []segment {
	var segs []segment
	last := 0
	for i := 0; i < len(rs); {
		var best *AddedToken
		bestLen := 0
		for k := range t.added {
			a := &t.added[k]
			c := []rune(a.Content)
			if len(c) > bestLen && i+len(c) <= len(rs) && string(rs[i:i+len(c)]) == a.Content {
				best, bestLen = a, len(c)
			}
		}
		if best == nil {
			i++
			continue
		}
		start, end := i, i+bestLen
		if best.LStrip {
			for start > last && isRustWhitespace(rs[start-1]) {
				start--
			}
		}
		if best.RStrip {
			for end < len(rs) && isRustWhitespace(rs[end]) {
				end++
			}
		}
		if start > last {
			segs = append(segs, segment{start: last, end: start})
		}
		segs = append(segs, segment{start: start, end: end, added: best})
		last, i = end, end
	}
	if last < len(rs) || len(segs) == 0 {
		segs = append(segs, segment{start: last, end: len(rs)})
	}
	return segs
}

// TokenToID returns the ID of a token string.
func (t *Tokenizer) TokenToID(tok string) (int, bool) {
	for _, a := range t.added {
		if a.Content == tok {
			return a.ID, true
		}
	}
	return t.model.tokenToID(tok)
}

// IDToToken returns the token string of an ID.
func (t *Tokenizer) IDToToken(id int) (string, bool) {
	if s, ok := t.addedByID[id]; ok {
		return s, true
	}
	return t.model.idToToken(id)
}

// VocabSize returns the number of entries in the model vocabulary.
func (t *Tokenizer) VocabSize() int { return t.model.vocabSize() }

// modelType returns the type of the model. Older files (GPT-2) omit it;
// tokenizers then recognizes the model by its fields, and so do we.
func modelType(raw json.RawMessage) (string, error) {
	var v map[string]json.RawMessage
	if err := json.Unmarshal(raw, &v); err != nil {
		return "", fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if _, ok := v["type"]; ok {
		return componentType(raw)
	}
	switch {
	case v["merges"] != nil:
		return "BPE", nil
	case v["max_input_chars_per_word"] != nil:
		return "WordPiece", nil
	case v["unk_id"] != nil:
		return "Unigram", nil
	}
	return "", fmt.Errorf("%w: model without type", ErrCorrupt)
}

func componentType(raw json.RawMessage) (string, error) {
	var v struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return "", fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if v.Type == "" {
		return "", fmt.Errorf("%w: component without type", ErrCorrupt)
	}
	return v.Type, nil
}

func isNull(raw json.RawMessage) bool {
	return len(bytes.TrimSpace(raw)) == 0 || strings.TrimSpace(string(raw)) == "null"
}
