package tokenize

import (
	"encoding/json"
	"fmt"
)

// preTokenizer splits normalized text into pieces that the model tokenizes
// separately (TOK-012). Pieces keep their alignment to the original text.
type preTokenizer interface {
	preTokenize(splits []*normString) []*normString
}

func parsePreTokenizer(raw json.RawMessage) (preTokenizer, error) {
	if isNull(raw) {
		return nil, nil
	}
	typ, err := componentType(raw)
	if err != nil {
		return nil, err
	}
	switch typ {
	case "Sequence":
		var v struct {
			PreTokenizers []json.RawMessage `json:"pretokenizers"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		var seq sequencePreTokenizer
		for _, r := range v.PreTokenizers {
			p, err := parsePreTokenizer(r)
			if err != nil {
				return nil, err
			}
			if p != nil {
				seq = append(seq, p)
			}
		}
		return seq, nil
	case "BertPreTokenizer":
		return bertPreTokenizer{}, nil
	case "WhitespaceSplit":
		return whitespaceSplit{}, nil
	case "ByteLevel":
		prefix, _, regex, err := parseByteLevel(raw)
		if err != nil {
			return nil, err
		}
		return byteLevelPre{addPrefixSpace: prefix, useRegex: regex}, nil
	case "Metaspace":
		var v struct {
			Replacement    string  `json:"replacement"`
			AddPrefixSpace *bool   `json:"add_prefix_space"`
			PrependScheme  *string `json:"prepend_scheme"`
			Split          *bool   `json:"split"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		return newMetaspace(v.Replacement, v.AddPrefixSpace, v.PrependScheme, v.Split)
	}
	return nil, fmt.Errorf("%w: pre-tokenizer %q", ErrUnsupported, typ)
}

type sequencePreTokenizer []preTokenizer

func (s sequencePreTokenizer) preTokenize(splits []*normString) []*normString {
	for _, p := range s {
		splits = p.preTokenize(splits)
	}
	return splits
}

// whitespaceSplit splits on white space and drops it (WhitespaceSplit).
// White space is Rust's char::is_whitespace (see isRustWhitespace).
type whitespaceSplit struct{}

func (whitespaceSplit) preTokenize(splits []*normString) []*normString {
	var out []*normString
	for _, s := range splits {
		start := -1
		for i, r := range s.runes {
			if isRustWhitespace(r) {
				if start >= 0 {
					out = append(out, s.slice(start, i))
					start = -1
				}
			} else if start < 0 {
				start = i
			}
		}
		if start >= 0 {
			out = append(out, s.slice(start, len(s.runes)))
		}
	}
	return out
}

type prependScheme int

const (
	prependAlways prependScheme = iota
	prependFirst
	prependNever
)

// metaspace replaces spaces by a visible marker (usually ▁), optionally
// prepends one, and splits before every marker (Metaspace).
type metaspace struct {
	replacement rune
	scheme      prependScheme
	split       bool
}

func newMetaspace(replacement string, addPrefixSpace *bool, scheme *string, split *bool) (*metaspace, error) {
	rs := []rune(replacement)
	if len(rs) != 1 {
		return nil, fmt.Errorf("%w: Metaspace replacement %q must be one character", ErrCorrupt, replacement)
	}
	m := &metaspace{replacement: rs[0], scheme: prependAlways, split: true}
	switch {
	case scheme != nil:
		switch *scheme {
		case "always":
			m.scheme = prependAlways
		case "first":
			m.scheme = prependFirst
		case "never":
			m.scheme = prependNever
		default:
			return nil, fmt.Errorf("%w: Metaspace prepend_scheme %q", ErrUnsupported, *scheme)
		}
	case addPrefixSpace != nil && !*addPrefixSpace:
		// Legacy format: add_prefix_space=false means never.
		m.scheme = prependNever
	}
	if split != nil {
		m.split = *split
	}
	return m, nil
}

func (m *metaspace) preTokenize(splits []*normString) []*normString {
	var out []*normString
	for _, s := range splits {
		// Replacing one rune by one rune keeps its alignment, so this is
		// the same as NormalizedString::replace, without copying.
		for i, r := range s.runes {
			if r == ' ' {
				s.runes[i] = m.replacement
			}
		}
		prepend := m.scheme == prependAlways ||
			(m.scheme == prependFirst && len(s.align) > 0 && s.align[0].start == 0)
		if prepend && (len(s.runes) == 0 || s.runes[0] != m.replacement) {
			s.prepend([]rune{m.replacement})
		}
		if !m.split {
			out = append(out, s)
			continue
		}
		// Split so that every marker starts a new piece (MergedWithNext).
		start := 0
		for i, r := range s.runes {
			if r == m.replacement && i > start {
				out = append(out, s.slice(start, i))
				start = i
			}
		}
		if start < len(s.runes) {
			out = append(out, s.slice(start, len(s.runes)))
		}
	}
	return out
}
