package tokenize

import (
	"encoding/json"
	"fmt"
	"strings"
)

// decoder turns tokens back into text (TOK-025).
type decoder interface {
	decode(tokens []string) []string
}

func parseDecoder(raw json.RawMessage) (decoder, error) {
	if isNull(raw) {
		return nil, nil
	}
	typ, err := componentType(raw)
	if err != nil {
		return nil, err
	}
	switch typ {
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
		m, err := newMetaspace(v.Replacement, v.AddPrefixSpace, v.PrependScheme, v.Split)
		if err != nil {
			return nil, err
		}
		return metaspaceDecoder{m}, nil
	case "ByteLevel":
		return byteLevelDecoder{}, nil
	case "WordPiece":
		v := struct {
			Prefix  *string `json:"prefix"`
			Cleanup *bool   `json:"cleanup"`
		}{}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		d := wordPieceDecoder{prefix: "##", cleanup: true}
		if v.Prefix != nil {
			d.prefix = *v.Prefix
		}
		if v.Cleanup != nil {
			d.cleanup = *v.Cleanup
		}
		return d, nil
	}
	return nil, fmt.Errorf("%w: decoder %q", ErrUnsupported, typ)
}

type metaspaceDecoder struct{ m *metaspace }

func (d metaspaceDecoder) decode(tokens []string) []string {
	out := make([]string, len(tokens))
	for i, tok := range tokens {
		var b strings.Builder
		for _, r := range tok {
			if r == d.m.replacement {
				if i == 0 && d.m.scheme != prependNever {
					continue
				}
				r = ' '
			}
			b.WriteRune(r)
		}
		out[i] = b.String()
	}
	return out
}

type wordPieceDecoder struct {
	prefix  string
	cleanup bool
}

func (d wordPieceDecoder) decode(tokens []string) []string {
	out := make([]string, len(tokens))
	for i, tok := range tokens {
		if i != 0 {
			if strings.HasPrefix(tok, d.prefix) {
				tok = strings.Replace(tok, d.prefix, "", 1)
			} else {
				tok = " " + tok
			}
		}
		if d.cleanup {
			tok = cleanupSequential(tok)
		}
		out[i] = tok
	}
	return out
}

// cleanupSequential applies the replacements one after another, like the
// chained str::replace calls in tokenizers.
func cleanupSequential(s string) string {
	for _, p := range [][2]string{
		{" .", "."}, {" ?", "?"}, {" !", "!"}, {" ,", ","}, {" ' ", "'"}, {" n't", "n't"},
		{" 'm", "'m"}, {" do not", " don't"}, {" 's", "'s"}, {" 've", "'ve"}, {" 're", "'re"},
	} {
		s = strings.ReplaceAll(s, p[0], p[1])
	}
	return s
}

// Decode turns IDs back into text, mainly for debugging and tests
// (TOK-025). If skipSpecial is set, added tokens marked as special are
// skipped, as in tokenizers; a post-processor token that is not in the
// added vocabulary is kept. Unknown IDs are ignored.
func (t *Tokenizer) Decode(ids []int, skipSpecial bool) string {
	tokens := make([]string, 0, len(ids))
	for _, id := range ids {
		if skipSpecial && t.specialIDs[id] {
			continue
		}
		if s, ok := t.IDToToken(id); ok {
			tokens = append(tokens, s)
		}
	}
	if t.decoder == nil {
		return strings.Join(tokens, " ")
	}
	return strings.Join(t.decoder.decode(tokens), "")
}
