package tokenize

import (
	"encoding/json"
	"fmt"
)

// templateItem is one element of a TemplateProcessing template: either a
// special token or one of the input sequences "A" and "B".
type templateItem struct {
	special string // special token id, empty for a sequence
	seq     string // "A" or "B"
	typeID  int
}

// specialToken is an entry of TemplateProcessing.special_tokens.
type specialToken struct {
	ids    []int
	tokens []string
}

// postProcessor adds special tokens and type IDs (TOK-015).
type postProcessor struct {
	single, pair []templateItem
	specials     map[string]specialToken
	// trimOffsets removes spaces from the offsets of byte-level tokens
	// before the special tokens are added (ByteLevel, RobertaProcessing).
	trimOffsets, addPrefixSpace bool
}

func parsePostProcessor(raw json.RawMessage) (*postProcessor, error) {
	if isNull(raw) {
		return nil, nil
	}
	typ, err := componentType(raw)
	if err != nil {
		return nil, err
	}
	switch typ {
	case "BertProcessing":
		return parseBertProcessing(raw)
	case "RobertaProcessing":
		return parseRobertaProcessing(raw)
	case "ByteLevel":
		return byteLevelProcessor(raw)
	case "TemplateProcessing":
		var v struct {
			Single        []map[string]json.RawMessage `json:"single"`
			Pair          []map[string]json.RawMessage `json:"pair"`
			SpecialTokens map[string]struct {
				IDs    []int    `json:"ids"`
				Tokens []string `json:"tokens"`
			} `json:"special_tokens"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, fmt.Errorf("%w: TemplateProcessing: %v", ErrCorrupt, err)
		}
		p := &postProcessor{specials: map[string]specialToken{}}
		for k, s := range v.SpecialTokens {
			if len(s.IDs) != len(s.Tokens) {
				return nil, fmt.Errorf("%w: TemplateProcessing special token %q", ErrCorrupt, k)
			}
			p.specials[k] = specialToken{ids: s.IDs, tokens: s.Tokens}
		}
		if p.single, err = parseTemplate(v.Single, p.specials); err != nil {
			return nil, err
		}
		if p.pair, err = parseTemplate(v.Pair, p.specials); err != nil {
			return nil, err
		}
		return p, nil
	}
	return nil, fmt.Errorf("%w: post-processor %q", ErrUnsupported, typ)
}

func parseTemplate(items []map[string]json.RawMessage, specials map[string]specialToken) ([]templateItem, error) {
	var out []templateItem
	for _, it := range items {
		var v struct {
			ID     string `json:"id"`
			TypeID int    `json:"type_id"`
		}
		switch {
		case it["SpecialToken"] != nil:
			if err := json.Unmarshal(it["SpecialToken"], &v); err != nil {
				return nil, fmt.Errorf("%w: template: %v", ErrCorrupt, err)
			}
			if _, ok := specials[v.ID]; !ok {
				return nil, fmt.Errorf("%w: template uses unknown special token %q", ErrCorrupt, v.ID)
			}
			out = append(out, templateItem{special: v.ID, typeID: v.TypeID})
		case it["Sequence"] != nil:
			if err := json.Unmarshal(it["Sequence"], &v); err != nil {
				return nil, fmt.Errorf("%w: template: %v", ErrCorrupt, err)
			}
			if v.ID != "A" && v.ID != "B" {
				return nil, fmt.Errorf("%w: template sequence %q", ErrCorrupt, v.ID)
			}
			out = append(out, templateItem{seq: v.ID, typeID: v.TypeID})
		default:
			return nil, fmt.Errorf("%w: template item", ErrCorrupt)
		}
	}
	return out, nil
}

// apply builds the final encoding from the encodings of sequence A and, for
// pairs, B.
func (p *postProcessor) apply(a, b *Encoding) Encoding {
	tmpl := p.single
	if b != nil {
		tmpl = p.pair
	}
	if p.trimOffsets {
		trimOffsets(a, p.addPrefixSpace)
		if b != nil {
			trimOffsets(b, p.addPrefixSpace)
		}
	}
	var out Encoding
	size := a.Len() + p.added(b != nil)
	if b != nil {
		size += b.Len()
	}
	out.reserve(size)
	for _, it := range tmpl {
		if it.special != "" {
			s := p.specials[it.special]
			for i, id := range s.ids {
				out.appendToken(id, s.tokens[i], it.typeID, Offset{}, Offset{}, true)
			}
			continue
		}
		src := a
		if it.seq == "B" {
			src = b
		}
		if src == nil {
			continue
		}
		for i := range src.IDs {
			out.appendToken(src.IDs[i], src.Tokens[i], it.typeID, src.Offsets[i], src.ByteOffsets[i], false)
		}
		out.Truncated = out.Truncated || src.Truncated
	}
	return out
}

// added returns how many special tokens the template adds.
func (p *postProcessor) added(pair bool) int {
	tmpl := p.single
	if pair {
		tmpl = p.pair
	}
	n := 0
	for _, it := range tmpl {
		if it.special != "" {
			n += len(p.specials[it.special].ids)
		}
	}
	return n
}
