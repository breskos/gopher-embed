package tokenize

import (
	"encoding/json"
	"fmt"
	"unicode"

	"github.com/breskos/gopher-embed/internal/unicodedata"
)

// --- normalizer ---------------------------------------------------------

// bertNormalizer is BertNormalizer: clean control characters, put spaces
// around CJK ideographs, optionally strip accents and lowercase.
type bertNormalizer struct {
	cleanText, chineseChars, stripAccents, lowercase bool
}

func parseBertNormalizer(raw json.RawMessage) (normalizer, error) {
	v := struct {
		CleanText    *bool `json:"clean_text"`
		ChineseChars *bool `json:"handle_chinese_chars"`
		StripAccents *bool `json:"strip_accents"`
		Lowercase    *bool `json:"lowercase"`
	}{}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: BertNormalizer: %v", ErrCorrupt, err)
	}
	b := &bertNormalizer{cleanText: true, chineseChars: true, lowercase: true}
	if v.CleanText != nil {
		b.cleanText = *v.CleanText
	}
	if v.ChineseChars != nil {
		b.chineseChars = *v.ChineseChars
	}
	if v.Lowercase != nil {
		b.lowercase = *v.Lowercase
	}
	// strip_accents defaults to the value of lowercase, as in tokenizers.
	b.stripAccents = b.lowercase
	if v.StripAccents != nil {
		b.stripAccents = *v.StripAccents
	}
	return b, nil
}

func (b *bertNormalizer) normalize(n *normString) {
	if b.cleanText {
		n.filter(func(r rune) bool { return r != 0 && r != 0xFFFD && !isBertControl(r) })
		n.mapRunes(func(r rune) rune {
			if isBertWhitespace(r) {
				return ' '
			}
			return r
		})
	}
	if b.chineseChars {
		changes := make([]change, 0, len(n.runes))
		touched := false
		for _, r := range n.runes {
			if isCJK(r) {
				changes = append(changes, change{' ', 0}, change{r, 1}, change{' ', 1})
				touched = true
			} else {
				changes = append(changes, change{r, 0})
			}
		}
		if touched {
			n.transformRange(0, len(n.runes), changes, 0)
		}
	}
	if b.stripAccents {
		n.unicodeNormalize(unicodedata.NFD)
		stripAccents{}.normalize(n)
	}
	if b.lowercase {
		n.lowercase()
	}
}

func isBertWhitespace(r rune) bool {
	return r == '\t' || r == '\n' || r == '\r' || unicode.IsSpace(r)
}

// isBertControl is the "is_control" of BertNormalizer: the Unicode "Other"
// categories, except tab, newline and carriage return.
func isBertControl(r rune) bool {
	if r == '\t' || r == '\n' || r == '\r' {
		return false
	}
	return unicode.In(r, unicode.Cc, unicode.Cf, unicode.Co, unicode.Cs) || !isAssigned(r)
}

func isAssigned(r rune) bool {
	for _, t := range unicode.Categories {
		if unicode.Is(t, r) {
			return true
		}
	}
	return false
}

func isCJK(r rune) bool {
	switch {
	case r >= 0x4E00 && r <= 0x9FFF,
		r >= 0x3400 && r <= 0x4DBF,
		r >= 0x20000 && r <= 0x2A6DF,
		r >= 0x2A700 && r <= 0x2B73F,
		r >= 0x2B740 && r <= 0x2B81F,
		r >= 0x2B820 && r <= 0x2CEAF,
		r >= 0xF900 && r <= 0xFAFF,
		r >= 0x2F800 && r <= 0x2FA1F:
		return true
	}
	return false
}

// filter removes the runes for which keep is false. A removed rune is
// attributed to the previous kept rune, as in NormalizedString::filter.
func (n *normString) filter(keep func(rune) bool) {
	changes := make([]change, 0, len(n.runes))
	removed, leading := 0, 0
	var last rune
	haveLast := false
	any := false
	for _, r := range n.runes {
		if keep(r) {
			if haveLast {
				changes = append(changes, change{last, -removed})
			} else {
				leading = removed
			}
			last, haveLast, removed = r, true, 0
		} else {
			removed++
			any = true
		}
	}
	if !any {
		return
	}
	if haveLast {
		changes = append(changes, change{last, -removed})
	}
	n.transformRange(0, len(n.runes), changes, leading)
}

// mapRunes replaces every rune by f(rune), one to one.
func (n *normString) mapRunes(f func(rune) rune) {
	for i, r := range n.runes {
		n.runes[i] = f(r)
	}
}

// lowercase applies Unicode lowercase mapping. The only unconditional
// one-to-many mapping (U+0130) is handled like Rust's char::to_lowercase.
func (n *normString) lowercase() {
	changes := make([]change, 0, len(n.runes))
	multi := false
	for _, r := range n.runes {
		if r == 0x130 {
			changes = append(changes, change{'i', 0}, change{0x307, 1})
			multi = true
			continue
		}
		changes = append(changes, change{unicode.ToLower(r), 0})
	}
	if !multi {
		for i := range n.runes {
			n.runes[i] = changes[i].r
		}
		return
	}
	n.transformRange(0, len(n.runes), changes, 0)
}

// --- pre-tokenizer ------------------------------------------------------

// bertPreTokenizer splits on white space (removed) and on punctuation
// (kept as separate pieces).
type bertPreTokenizer struct{}

func (bertPreTokenizer) preTokenize(splits []*normString) []*normString {
	var out []*normString
	for _, s := range (whitespaceSplit{}).preTokenize(splits) {
		start := 0
		for i, r := range s.runes {
			if isBertPunct(r) {
				if i > start {
					out = append(out, s.slice(start, i))
				}
				out = append(out, s.slice(i, i+1))
				start = i + 1
			}
		}
		if start < len(s.runes) {
			out = append(out, s.slice(start, len(s.runes)))
		}
	}
	return out
}

func isBertPunct(r rune) bool {
	// Rust's is_ascii_punctuation also covers ASCII symbols such as $ + < = > ^ ` | ~.
	return unicode.IsPunct(r) || (r < 0x80 && unicode.IsSymbol(r))
}

// --- model --------------------------------------------------------------

// wordPiece is the greedy longest-match-first WordPiece model (BERT).
type wordPiece struct {
	vocab    map[string]int
	inverse  []string
	unk      string
	unkID    int
	prefix   string
	maxChars int
}

func parseWordPiece(raw json.RawMessage) (*wordPiece, error) {
	v := struct {
		UnkToken string         `json:"unk_token"`
		Prefix   *string        `json:"continuing_subword_prefix"`
		MaxChars *int           `json:"max_input_chars_per_word"`
		Vocab    map[string]int `json:"vocab"`
	}{}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: WordPiece: %v", ErrCorrupt, err)
	}
	w := &wordPiece{vocab: v.Vocab, unk: v.UnkToken, prefix: "##", maxChars: 100}
	if v.Prefix != nil {
		w.prefix = *v.Prefix
	}
	if v.MaxChars != nil {
		w.maxChars = *v.MaxChars
	}
	id, ok := w.vocab[w.unk]
	if !ok {
		return nil, fmt.Errorf("%w: WordPiece unk_token %q not in vocabulary", ErrCorrupt, w.unk)
	}
	w.unkID = id
	w.inverse = make([]string, len(w.vocab))
	for tok, id := range w.vocab {
		if id < 0 || id >= len(w.inverse) || w.inverse[id] != "" {
			return nil, fmt.Errorf("%w: WordPiece ids are not 0..n-1", ErrCorrupt)
		}
		w.inverse[id] = tok
	}
	return w, nil
}

func (w *wordPiece) tokenize(rs []rune) []token {
	if len(rs) == 0 {
		return nil
	}
	unk := []token{{id: w.unkID, value: w.unk, start: 0, end: len(rs)}}
	if len(rs) > w.maxChars {
		return unk
	}
	var out []token
	for start := 0; start < len(rs); {
		end := len(rs)
		found := false
		for ; start < end; end-- {
			s := string(rs[start:end])
			if start > 0 {
				s = w.prefix + s
			}
			if id, ok := w.vocab[s]; ok {
				out = append(out, token{id: id, value: s, start: start, end: end})
				found = true
				break
			}
		}
		if !found {
			return unk
		}
		start = end
	}
	return out
}

func (w *wordPiece) tokenToID(s string) (int, bool) {
	id, ok := w.vocab[s]
	return id, ok
}

func (w *wordPiece) idToToken(id int) (string, bool) {
	if id < 0 || id >= len(w.inverse) {
		return "", false
	}
	return w.inverse[id], true
}

func (w *wordPiece) vocabSize() int { return len(w.inverse) }

// --- post-processors ----------------------------------------------------

// bertProcessing is [CLS] A [SEP] (B [SEP]) with type IDs 0 and 1,
// expressed as a template.
func parseBertProcessing(raw json.RawMessage) (*postProcessor, error) {
	var v struct {
		Sep [2]json.RawMessage `json:"sep"`
		Cls [2]json.RawMessage `json:"cls"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: BertProcessing: %v", ErrCorrupt, err)
	}
	sep, sepID, err := tokenAndID(v.Sep)
	if err != nil {
		return nil, err
	}
	cls, clsID, err := tokenAndID(v.Cls)
	if err != nil {
		return nil, err
	}
	return &postProcessor{
		single: []templateItem{{special: cls}, {seq: "A"}, {special: sep}},
		pair:   []templateItem{{special: cls}, {seq: "A"}, {special: sep}, {seq: "B", typeID: 1}, {special: sep, typeID: 1}},
		specials: map[string]specialToken{
			cls: {ids: []int{clsID}, tokens: []string{cls}},
			sep: {ids: []int{sepID}, tokens: []string{sep}},
		},
	}, nil
}

// parseRobertaProcessing is <s> A </s> (</s> B </s>), all type IDs 0.
// trim_offsets only matters for byte-level BPE, which is not supported, so
// files that request it are rejected rather than tokenized with different
// offsets.
func parseRobertaProcessing(raw json.RawMessage) (*postProcessor, error) {
	var v struct {
		Sep         [2]json.RawMessage `json:"sep"`
		Cls         [2]json.RawMessage `json:"cls"`
		TrimOffsets *bool              `json:"trim_offsets"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: RobertaProcessing: %v", ErrCorrupt, err)
	}
	if v.TrimOffsets == nil || *v.TrimOffsets {
		return nil, fmt.Errorf("%w: RobertaProcessing with trim_offsets", ErrUnsupported)
	}
	sep, sepID, err := tokenAndID(v.Sep)
	if err != nil {
		return nil, err
	}
	cls, clsID, err := tokenAndID(v.Cls)
	if err != nil {
		return nil, err
	}
	return &postProcessor{
		single: []templateItem{{special: cls}, {seq: "A"}, {special: sep}},
		pair:   []templateItem{{special: cls}, {seq: "A"}, {special: sep}, {special: sep}, {seq: "B"}, {special: sep}},
		specials: map[string]specialToken{
			cls: {ids: []int{clsID}, tokens: []string{cls}},
			sep: {ids: []int{sepID}, tokens: []string{sep}},
		},
	}, nil
}

func tokenAndID(v [2]json.RawMessage) (string, int, error) {
	var s string
	var id int
	if err := json.Unmarshal(v[0], &s); err != nil {
		return "", 0, fmt.Errorf("%w: special token: %v", ErrCorrupt, err)
	}
	if err := json.Unmarshal(v[1], &id); err != nil {
		return "", 0, fmt.Errorf("%w: special token id: %v", ErrCorrupt, err)
	}
	return s, id, nil
}
