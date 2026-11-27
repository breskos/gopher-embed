package tokenize

import (
	"encoding/json"
	"fmt"
	"unicode"
	"unicode/utf8"
)

// Byte-level BPE (GPT-2, RoBERTa) works on bytes, each shown as a visible
// character: printable Latin-1 bytes stand for themselves, the others are
// mapped to U+0100 and above (bytes_to_unicode in GPT-2).
var byteToRune, runeToByte = byteLevelAlphabet()

func byteLevelAlphabet() ([256]rune, map[rune]byte) {
	var b2r [256]rune
	r2b := make(map[rune]byte, 256)
	printable := func(b int) bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	n := 0
	for b := 0; b < 256; b++ {
		r := rune(b)
		if !printable(b) {
			r = rune(256 + n)
			n++
		}
		b2r[b] = r
		r2b[r] = byte(b)
	}
	return b2r, r2b
}

type byteLevelConfig struct {
	AddPrefixSpace *bool `json:"add_prefix_space"`
	TrimOffsets    *bool `json:"trim_offsets"`
	UseRegex       *bool `json:"use_regex"`
}

func parseByteLevel(raw json.RawMessage) (prefix, trim, regex bool, err error) {
	var v byteLevelConfig
	if err := json.Unmarshal(raw, &v); err != nil {
		return false, false, false, fmt.Errorf("%w: ByteLevel: %v", ErrCorrupt, err)
	}
	prefix, trim, regex = true, true, true
	if v.AddPrefixSpace != nil {
		prefix = *v.AddPrefixSpace
	}
	if v.TrimOffsets != nil {
		trim = *v.TrimOffsets
	}
	if v.UseRegex != nil {
		regex = *v.UseRegex
	}
	return prefix, trim, regex, nil
}

// byteLevelPre is the ByteLevel pre-tokenizer: optionally a leading space,
// the GPT-2 split, then every character replaced by the characters of its
// UTF-8 bytes. All byte characters of one rune keep that rune's alignment.
type byteLevelPre struct {
	addPrefixSpace, useRegex bool
}

func (p byteLevelPre) preTokenize(splits []*normString) []*normString {
	var out []*normString
	for _, s := range splits {
		if p.addPrefixSpace && (len(s.runes) == 0 || s.runes[0] != ' ') {
			s.prepend([]rune{' '})
		}
		if !p.useRegex {
			out = append(out, s)
			continue
		}
		for i := 0; i < len(s.runes); {
			j := gpt2Next(s.runes, i)
			out = append(out, s.slice(i, j))
			i = j
		}
	}
	for _, s := range out {
		toByteLevel(s)
	}
	return out
}

func toByteLevel(s *normString) {
	changes := make([]change, 0, len(s.runes))
	var buf [utf8.UTFMax]byte
	for _, r := range s.runes {
		n := utf8.EncodeRune(buf[:], r)
		for k := 0; k < n; k++ {
			d := 0
			if k > 0 {
				d = 1
			}
			changes = append(changes, change{byteToRune[buf[k]], d})
		}
	}
	s.transformRange(0, len(s.runes), changes, 0)
}

// gpt2Next returns the end of the match at i of the GPT-2 pattern
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// with Oniguruma's ordered alternation. Go's regexp has no look-ahead, so
// the pattern is matched by hand. \s is the White_Space property; \p{L} and
// \p{N} come from Go's unicode tables, which may differ from Oniguruma's
// for characters assigned in newer Unicode versions.
func gpt2Next(rs []rune, i int) int {
	n := len(rs)
	if rs[i] == '\'' && i+1 < n {
		switch rs[i+1] {
		case 's', 't', 'm', 'd':
			return i + 2
		case 'r', 'v', 'l':
			want := map[rune]rune{'r': 'e', 'v': 'e', 'l': 'l'}[rs[i+1]]
			if i+2 < n && rs[i+2] == want {
				return i + 3
			}
		}
	}
	for _, class := range []func(rune) bool{unicode.IsLetter, unicode.IsNumber, isGPT2Other} {
		start := i
		if rs[i] == ' ' && i+1 < n && class(rs[i+1]) {
			start = i + 1
		} else if !class(rs[i]) {
			continue
		}
		j := start
		for j < n && class(rs[j]) {
			j++
		}
		return j
	}
	// White space: \s+(?!\S) leaves the last space for the next word, then \s+.
	j := i
	for j < n && isRustWhitespace(rs[j]) {
		j++
	}
	if j < n && j-i >= 2 {
		return j - 1
	}
	if j == i {
		return i + 1 // unreachable: every rune is in one of the classes
	}
	return j
}

func isGPT2Other(r rune) bool {
	return !isRustWhitespace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

// byteLevelDecoder maps byte characters back to bytes and decodes them as
// UTF-8, replacing invalid sequences like String::from_utf8_lossy. A token
// with a character outside the byte alphabet is taken as is.
type byteLevelDecoder struct{}

func (byteLevelDecoder) decode(tokens []string) []string {
	var b []byte
	for _, tok := range tokens {
		start := len(b)
		ok := true
		for _, r := range tok {
			c, in := runeToByte[r]
			if !in {
				ok = false
				break
			}
			b = append(b, c)
		}
		if !ok {
			b = append(b[:start], tok...)
		}
	}
	rs, _ := decodeText(string(b))
	return []string{string(rs)}
}

// trimOffsets is process_offsets of the ByteLevel and RobertaProcessing
// post-processors: offsets do not cover leading or trailing spaces (Ġ or
// white space) of a token, except the single space that add_prefix_space
// put before the first word.
func trimOffsets(e *Encoding, addPrefixSpace bool) {
	space := byteToRune[' ']
	isSpace := func(r rune) bool { return r == space || isRustWhitespace(r) }
	for i, tok := range e.Tokens {
		rs := []rune(tok)
		lead := 0
		for lead < len(rs) && isSpace(rs[lead]) {
			lead++
		}
		trail := 0
		for trail < len(rs) && isSpace(rs[len(rs)-1-trail]) {
			trail++
		}
		if lead == 0 && trail == 0 {
			continue
		}
		o, bo := &e.Offsets[i], &e.ByteOffsets[i]
		if lead > 0 {
			if (i == 0 || bo.Start == 0) && addPrefixSpace && lead == 1 {
				lead = 0
			}
			o.Start = min(o.Start+lead, o.End)
			bo.Start = min(bo.Start+lead, bo.End)
		}
		if trail > 0 {
			if bo.End >= trail {
				bo.End = max(bo.End-trail, bo.Start)
			}
			if o.End >= trail {
				o.End = max(o.End-trail, o.Start)
			}
		}
	}
}

// byteLevelProcessor is the ByteLevel post-processor: no special tokens,
// the second text of a pair gets type ID 1.
func byteLevelProcessor(raw json.RawMessage) (*postProcessor, error) {
	prefix, trim, _, err := parseByteLevel(raw)
	if err != nil {
		return nil, err
	}
	return &postProcessor{
		single:         []templateItem{{seq: "A"}},
		pair:           []templateItem{{seq: "A"}, {seq: "B", typeID: 1}},
		specials:       map[string]specialToken{},
		trimOffsets:    trim,
		addPrefixSpace: prefix,
	}, nil
}
