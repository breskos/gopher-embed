package tokenize

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"regexp"
	"unicode/utf8"

	"github.com/breskos/gopher-embed/internal/unicodedata"
)

// normalizer is one normalization step (TOK-011).
type normalizer interface {
	normalize(n *normString)
}

func parseNormalizer(raw json.RawMessage) (normalizer, error) {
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
			Normalizers []json.RawMessage `json:"normalizers"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		var seq sequenceNormalizer
		for _, r := range v.Normalizers {
			n, err := parseNormalizer(r)
			if err != nil {
				return nil, err
			}
			if n != nil {
				seq = append(seq, n)
			}
		}
		return seq, nil
	case "NFC":
		return unicodeNormalizer{unicodedata.NFC}, nil
	case "NFD":
		return unicodeNormalizer{unicodedata.NFD}, nil
	case "NFKC":
		return unicodeNormalizer{unicodedata.NFKC}, nil
	case "NFKD":
		return unicodeNormalizer{unicodedata.NFKD}, nil
	case "Lowercase":
		return lowercaseNormalizer{}, nil
	case "StripAccents":
		return stripAccents{}, nil
	case "Prepend":
		var v struct {
			Prepend string `json:"prepend"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		return prependNormalizer([]rune(v.Prepend)), nil
	case "BertNormalizer":
		return parseBertNormalizer(raw)
	case "Precompiled":
		var v struct {
			Charsmap string `json:"precompiled_charsmap"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		return newPrecompiled(v.Charsmap)
	case "Strip":
		v := struct {
			Left  *bool `json:"strip_left"`
			Right *bool `json:"strip_right"`
		}{}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		st := stripNormalizer{left: true, right: true}
		if v.Left != nil {
			st.left = *v.Left
		}
		if v.Right != nil {
			st.right = *v.Right
		}
		return st, nil
	case "Replace":
		var v struct {
			Pattern pattern `json:"pattern"`
			Content string  `json:"content"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, err
		}
		re, err := v.Pattern.compile()
		if err != nil {
			return nil, fmt.Errorf("replace normalizer: %w", err)
		}
		return &replaceNormalizer{re: re, content: []rune(v.Content)}, nil
	}
	return nil, fmt.Errorf("%w: normalizer %q", ErrUnsupported, typ)
}

// unicodeNormalizer applies one of the Unicode normalization forms with
// generated tables (TOK-011, internal/unicodedata).
type unicodeNormalizer struct{ form unicodedata.Form }

func (u unicodeNormalizer) normalize(n *normString) {
	n.unicodeNormalize(u.form)
}

func (n *normString) unicodeNormalize(form unicodedata.Form) {
	out, ds := unicodedata.NormalizeWithChanges(form, n.runes)
	changes := make([]change, len(out))
	for i := range out {
		changes[i] = change{out[i], ds[i]}
	}
	n.transformRange(0, len(n.runes), changes, 0)
}

type lowercaseNormalizer struct{}

func (lowercaseNormalizer) normalize(n *normString) { n.lowercase() }

// stripAccents removes combining marks (as tokenizers does, see isMark).
// It is used after NFD.
type stripAccents struct{}

func (stripAccents) normalize(n *normString) {
	n.filter(func(r rune) bool { return !isMark(r) })
}

// stripNormalizer removes white space (char::is_whitespace) at the start
// and/or end (Strip). The kept runes keep their alignment, as in
// NormalizedString::lrstrip.
type stripNormalizer struct{ left, right bool }

func (st stripNormalizer) normalize(n *normString) {
	lead, trail := 0, 0
	if st.left {
		for lead < len(n.runes) && isRustWhitespace(n.runes[lead]) {
			lead++
		}
	}
	if st.right {
		for trail < len(n.runes)-lead && isRustWhitespace(n.runes[len(n.runes)-1-trail]) {
			trail++
		}
	}
	if lead == 0 && trail == 0 {
		return
	}
	n.runes = n.runes[lead : len(n.runes)-trail]
	n.align = n.align[lead : len(n.align)-trail]
}

type prependNormalizer []rune

func (p prependNormalizer) normalize(n *normString) { n.prepend(p) }

type sequenceNormalizer []normalizer

func (s sequenceNormalizer) normalize(n *normString) {
	for _, x := range s {
		x.normalize(n)
	}
}

// pattern is the "pattern" field of Replace and Split: either a literal
// string or a regular expression.
type pattern struct {
	String *string `json:"String"`
	Regex  *string `json:"Regex"`
}

func (p pattern) compile() (*regexp.Regexp, error) {
	switch {
	case p.String != nil:
		return regexp.Compile(regexp.QuoteMeta(*p.String))
	case p.Regex != nil:
		re, err := regexp.Compile(*p.Regex)
		if err != nil {
			// tokenizers uses Oniguruma; some of its syntax has no Go
			// equivalent. Report it instead of guessing (TOK-001).
			return nil, fmt.Errorf("%w: regex %q: %v", ErrUnsupported, *p.Regex, err)
		}
		return re, nil
	}
	return nil, fmt.Errorf("%w: empty pattern", ErrCorrupt)
}

// replaceNormalizer replaces every match of re by content (Replace).
type replaceNormalizer struct {
	re      *regexp.Regexp
	content []rune
}

func (r *replaceNormalizer) normalize(n *normString) {
	s := n.String()
	matches := r.re.FindAllStringIndex(s, -1)
	if len(matches) == 0 {
		return
	}
	// Convert byte positions to rune indices.
	runeAt := make([]int, len(s)+1)
	ri := 0
	for bi := range s {
		runeAt[bi] = ri
		ri++
	}
	runeAt[len(s)] = ri
	// Replace from the back so earlier indices stay valid.
	for k := len(matches) - 1; k >= 0; k-- {
		m := matches[k]
		if m[0] == m[1] {
			continue
		}
		n.replaceRange(runeAt[m[0]], runeAt[m[1]], r.content)
	}
}

// precompiled is the SentencePiece normalizer stored as a "precompiled
// charsmap": a darts-clone double-array trie over UTF-8 bytes whose values
// point into a pool of NUL-terminated replacement strings.
type precompiled struct {
	trie []uint32
	pool []byte
}

func newPrecompiled(b64 string) (*precompiled, error) {
	data, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, fmt.Errorf("%w: Precompiled: %v", ErrCorrupt, err)
	}
	if len(data) < 4 {
		return nil, fmt.Errorf("%w: Precompiled: charsmap too short", ErrCorrupt)
	}
	size := int(binary.LittleEndian.Uint32(data))
	if size%4 != 0 || size > len(data)-4 || size == 0 {
		return nil, fmt.Errorf("%w: Precompiled: bad trie size %d", ErrCorrupt, size)
	}
	p := &precompiled{trie: make([]uint32, size/4), pool: data[4+size:]}
	for i := range p.trie {
		p.trie[i] = binary.LittleEndian.Uint32(data[4+4*i:])
	}
	return p, nil
}

// transform returns the replacement for the shortest prefix of key that is
// in the trie, exactly like spm_precompiled's transform (which uses the first
// result of a common prefix search).
func (p *precompiled) transform(key []byte) ([]rune, bool) {
	v, ok := p.firstPrefix(key)
	if !ok || v < 0 || v >= len(p.pool) {
		return nil, false
	}
	end := v
	for end < len(p.pool) && p.pool[end] != 0 {
		end++
	}
	if !utf8.Valid(p.pool[v:end]) {
		return nil, false
	}
	return []rune(string(p.pool[v:end])), true
}

func (p *precompiled) firstPrefix(key []byte) (int, bool) {
	at := func(i uint32) (uint32, bool) {
		if int(i) >= len(p.trie) {
			return 0, false
		}
		return p.trie[i], true
	}
	pos := uint32(0)
	unit, ok := at(pos)
	if !ok {
		return 0, false
	}
	pos ^= dartsOffset(unit)
	for _, c := range key {
		if c == 0 {
			break
		}
		pos ^= uint32(c)
		unit, ok = at(pos)
		if !ok || dartsLabel(unit) != uint32(c) {
			return 0, false
		}
		pos ^= dartsOffset(unit)
		if dartsHasLeaf(unit) {
			leaf, ok := at(pos)
			if !ok {
				return 0, false
			}
			return int(leaf & (1<<31 - 1)), true
		}
	}
	return 0, false
}

func dartsHasLeaf(u uint32) bool  { return (u>>8)&1 == 1 }
func dartsLabel(u uint32) uint32  { return u & (1<<31 | 0xFF) }
func dartsOffset(u uint32) uint32 { return (u >> 10) << ((u & (1 << 9)) >> 6) }

// normalize applies the charsmap grapheme by grapheme. Graphemes shorter
// than 6 bytes are first looked up as a whole; otherwise, and if that fails,
// every rune is looked up on its own. This reproduces tokenizers'
// Precompiled normalizer, which in turn reproduces SentencePiece.
func (p *precompiled) normalize(n *normString) {
	var changes []change
	modified := false
	var buf []byte
	emit := func(oldCount int, repl []rune) {
		modified = true
		for _, r := range repl {
			changes = append(changes, change{r, 0})
		}
		diff := len(repl) - oldCount
		switch {
		case diff > 0:
			for k := len(changes) - diff; k < len(changes); k++ {
				changes[k].delta = 1
			}
		case diff < 0:
			if len(changes) > 0 {
				changes[len(changes)-1].delta += diff
			}
		}
	}
	rs := n.runes
	for i := 0; i < len(rs); {
		j := unicodedata.NextGraphemeBoundary(rs, i)
		g := rs[i:j]
		buf = appendRunes(buf[:0], g)
		if len(buf) < 6 {
			if repl, ok := p.transform(buf); ok {
				emit(len(g), repl)
				i = j
				continue
			}
		}
		for _, r := range g {
			buf = utf8.AppendRune(buf[:0], r)
			if repl, ok := p.transform(buf); ok {
				emit(1, repl)
			} else {
				changes = append(changes, change{r, 0})
			}
		}
		i = j
	}
	if modified {
		n.transformRange(0, len(n.runes), changes, 0)
	}
}

func appendRunes(b []byte, rs []rune) []byte {
	for _, r := range rs {
		b = utf8.AppendRune(b, r)
	}
	return b
}
