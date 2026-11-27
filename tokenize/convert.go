package tokenize

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// Files that LoadDir looks for, in this order (TOK-002).
const (
	TokenizerJSON   = "tokenizer.json"
	SentencePiece   = "sentencepiece.bpe.model"
	VocabTxt        = "vocab.txt"
	TokenizerConfig = "tokenizer_config.json"
)

// LoadDir loads the tokenizer of a model directory (TOK-002): tokenizer.json
// if present, otherwise sentencepiece.bpe.model (XLM-RoBERTa layout),
// otherwise vocab.txt (BERT WordPiece). For vocab.txt, the options of
// tokenizer_config.json (do_lower_case, strip_accents,
// tokenize_chinese_chars and the special tokens) are applied if the file
// exists. The result is the same tokenizer that Hugging Face transformers
// builds from these files.
func LoadDir(dir string) (*Tokenizer, error) {
	if p := filepath.Join(dir, TokenizerJSON); exists(p) {
		return Load(p)
	}
	if p := filepath.Join(dir, SentencePiece); exists(p) {
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		t, err := FromSentencePiece(data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		return t, nil
	}
	if p := filepath.Join(dir, VocabTxt); exists(p) {
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		opts := DefaultVocabOptions()
		if c := filepath.Join(dir, TokenizerConfig); exists(c) {
			if opts, err = vocabOptionsFromConfig(c); err != nil {
				return nil, err
			}
		}
		t, err := FromVocab(data, opts)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		return t, nil
	}
	return nil, fmt.Errorf("%s: %w: none of %s, %s, %s", dir, fs.ErrNotExist, TokenizerJSON, SentencePiece, VocabTxt)
}

func exists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

// VocabOptions configure a BERT tokenizer built from vocab.txt. They
// correspond to the arguments of BertTokenizer in transformers.
type VocabOptions struct {
	// Lowercase lowercases the text (do_lower_case).
	Lowercase bool
	// StripAccents removes accents; nil follows Lowercase.
	StripAccents *bool
	// ChineseChars puts spaces around CJK characters (tokenize_chinese_chars).
	ChineseChars bool
	// Special tokens.
	Unk, Sep, Pad, CLS, Mask string
}

// DefaultVocabOptions are the defaults of BertTokenizer: lowercase,
// accents follow lowercase, CJK characters split, [UNK] [SEP] [PAD] [CLS]
// [MASK].
func DefaultVocabOptions() VocabOptions {
	return VocabOptions{Lowercase: true, ChineseChars: true,
		Unk: "[UNK]", Sep: "[SEP]", Pad: "[PAD]", CLS: "[CLS]", Mask: "[MASK]"}
}

func vocabOptionsFromConfig(path string) (VocabOptions, error) {
	opts := DefaultVocabOptions()
	data, err := os.ReadFile(path)
	if err != nil {
		return opts, err
	}
	var c map[string]json.RawMessage
	if err := json.Unmarshal(data, &c); err != nil {
		return opts, fmt.Errorf("%s: %w: %v", path, ErrCorrupt, err)
	}
	boolField := func(name string, dst *bool) error {
		if raw, ok := c[name]; ok && !isNull(raw) {
			if err := json.Unmarshal(raw, dst); err != nil {
				return fmt.Errorf("%s: %w: %s: %v", path, ErrCorrupt, name, err)
			}
		}
		return nil
	}
	if err := boolField("do_lower_case", &opts.Lowercase); err != nil {
		return opts, err
	}
	if err := boolField("tokenize_chinese_chars", &opts.ChineseChars); err != nil {
		return opts, err
	}
	if raw, ok := c["strip_accents"]; ok && !isNull(raw) {
		var b bool
		if err := json.Unmarshal(raw, &b); err != nil {
			return opts, fmt.Errorf("%s: %w: strip_accents: %v", path, ErrCorrupt, err)
		}
		opts.StripAccents = &b
	}
	for name, dst := range map[string]*string{"unk_token": &opts.Unk, "sep_token": &opts.Sep, "pad_token": &opts.Pad, "cls_token": &opts.CLS, "mask_token": &opts.Mask} {
		raw, ok := c[name]
		if !ok || isNull(raw) {
			continue
		}
		// Either a string or an AddedToken object with "content".
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			var obj struct {
				Content string `json:"content"`
			}
			if err := json.Unmarshal(raw, &obj); err != nil || obj.Content == "" {
				return opts, fmt.Errorf("%s: %w: %s", path, ErrCorrupt, name)
			}
			s = obj.Content
		}
		*dst = s
	}
	return opts, nil
}

// splitLines splits like Python's readlines in text mode: \n, \r\n and \r
// end a line; a last line without line break counts.
func splitLines(s string) []string {
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	if s == "" {
		return nil
	}
	lines := strings.Split(s, "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

// FromVocab builds a BERT tokenizer from the contents of vocab.txt, one
// token per line, the line number being the ID (TOK-002). It is the
// tokenizer that BertTokenizerFast builds: BertNormalizer,
// BertPreTokenizer, WordPiece with ##, [CLS] A [SEP] (B [SEP]).
func FromVocab(vocab []byte, opts VocabOptions) (*Tokenizer, error) {
	lines := splitLines(string(vocab))
	ids := make(map[string]int, len(lines))
	for i, tok := range lines {
		if _, dup := ids[tok]; dup {
			return nil, fmt.Errorf("%w: vocab.txt has token %q twice", ErrUnsupported, tok)
		}
		ids[tok] = i
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("%w: empty vocab.txt", ErrCorrupt)
	}
	for _, s := range []string{opts.Unk, opts.CLS, opts.Sep} {
		if _, ok := ids[s]; !ok {
			return nil, fmt.Errorf("%w: special token %q not in vocab.txt", ErrCorrupt, s)
		}
	}
	var added []AddedToken
	for _, s := range []string{opts.Unk, opts.Sep, opts.Pad, opts.CLS, opts.Mask} {
		if s == "" {
			continue
		}
		id, ok := ids[s]
		if !ok {
			continue // tokens outside the vocabulary are not needed to encode
		}
		added = append(added, AddedToken{ID: id, Content: s, Special: true})
	}
	tmpl := func(seq string, typeID int) map[string]any {
		return map[string]any{"Sequence": map[string]any{"id": seq, "type_id": typeID}}
	}
	special := func(tok string, typeID int) map[string]any {
		return map[string]any{"SpecialToken": map[string]any{"id": tok, "type_id": typeID}}
	}
	doc := map[string]any{
		"added_tokens": added,
		"normalizer": map[string]any{"type": "BertNormalizer", "clean_text": true,
			"handle_chinese_chars": opts.ChineseChars, "strip_accents": opts.StripAccents, "lowercase": opts.Lowercase},
		"pre_tokenizer": map[string]any{"type": "BertPreTokenizer"},
		"post_processor": map[string]any{"type": "TemplateProcessing",
			"single": []any{special(opts.CLS, 0), tmpl("A", 0), special(opts.Sep, 0)},
			"pair":   []any{special(opts.CLS, 0), tmpl("A", 0), special(opts.Sep, 0), tmpl("B", 1), special(opts.Sep, 1)},
			"special_tokens": map[string]any{
				opts.CLS: map[string]any{"id": opts.CLS, "ids": []int{ids[opts.CLS]}, "tokens": []string{opts.CLS}},
				opts.Sep: map[string]any{"id": opts.Sep, "ids": []int{ids[opts.Sep]}, "tokens": []string{opts.Sep}},
			}},
		"decoder": map[string]any{"type": "WordPiece", "prefix": "##", "cleanup": true},
		"model": map[string]any{"type": "WordPiece", "unk_token": opts.Unk,
			"continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": ids},
	}
	return fromDoc(doc)
}

func fromDoc(doc map[string]any) (*Tokenizer, error) {
	data, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	return FromJSON(data)
}

// SentencePiece piece types (sentencepiece_model.proto).
const (
	spmNormal      = 1
	spmControl     = 3
	spmUserDefined = 4
)

type spmPiece struct {
	piece string
	score float32
	typ   int
}

type spmModel struct {
	pieces    []spmPiece
	modelType int
	charsmap  []byte
}

// FromSentencePiece builds a tokenizer from sentencepiece.bpe.model of an
// XLM-RoBERTa model (TOK-002), like XLMRobertaTokenizerFast does: Unigram
// with the fairseq IDs (<s> <pad> </s> <unk>, the pieces, <mask>), the
// precompiled charsmap, Strip on the right, runs of spaces as ▁,
// Metaspace and <s> A </s> (</s> B </s>).
func FromSentencePiece(model []byte) (*Tokenizer, error) {
	m, err := parseSentencePiece(model)
	if err != nil {
		return nil, err
	}
	if m.modelType != 1 {
		return nil, fmt.Errorf("%w: SentencePiece model type %d (only Unigram)", ErrUnsupported, m.modelType)
	}
	if len(m.pieces) < 3 {
		return nil, fmt.Errorf("%w: SentencePiece model with %d pieces", ErrCorrupt, len(m.pieces))
	}
	vocab := [][2]any{{"<s>", 0.0}, {"<pad>", 0.0}, {"</s>", 0.0}, {"<unk>", 0.0}}
	for _, p := range m.pieces[3:] {
		vocab = append(vocab, [2]any{p.piece, float64(p.score)})
	}
	vocab = append(vocab, [2]any{"<mask>", 0.0})
	ids := make(map[string]int, len(vocab))
	for i, v := range vocab {
		if _, ok := ids[v[0].(string)]; !ok {
			ids[v[0].(string)] = i
		}
	}
	added := []AddedToken{}
	addedIDs := map[int]bool{}
	add := func(a AddedToken) {
		if !addedIDs[a.ID] {
			addedIDs[a.ID] = true
			added = append(added, a)
		}
	}
	// Control and user-defined pieces become added tokens (SpmConverter).
	for _, p := range m.pieces {
		if p.typ != spmControl && p.typ != spmUserDefined {
			continue
		}
		id, ok := ids[p.piece]
		if !ok {
			id = len(vocab) + len(added)
		}
		add(AddedToken{ID: id, Content: p.piece, Special: p.typ == spmControl})
	}
	for _, s := range []string{"<s>", "<pad>", "</s>", "<unk>"} {
		add(AddedToken{ID: ids[s], Content: s, Special: true})
	}
	add(AddedToken{ID: ids["<mask>"], Content: "<mask>", LStrip: true, Normalized: true, Special: true})

	norms := []any{}
	if len(m.charsmap) > 0 {
		norms = append(norms, map[string]any{"type": "Precompiled", "precompiled_charsmap": base64.StdEncoding.EncodeToString(m.charsmap)})
	}
	norms = append(norms,
		map[string]any{"type": "Strip", "strip_left": false, "strip_right": true},
		map[string]any{"type": "Replace", "pattern": map[string]any{"Regex": " {2,}"}, "content": "▁"})
	meta := map[string]any{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}
	special := func(tok string) map[string]any {
		return map[string]any{"SpecialToken": map[string]any{"id": tok, "type_id": 0}}
	}
	seq := func(s string) map[string]any {
		return map[string]any{"Sequence": map[string]any{"id": s, "type_id": 0}}
	}
	doc := map[string]any{
		"added_tokens":  added,
		"normalizer":    map[string]any{"type": "Sequence", "normalizers": norms},
		"pre_tokenizer": meta,
		"decoder":       meta,
		"post_processor": map[string]any{"type": "TemplateProcessing",
			"single": []any{special("<s>"), seq("A"), special("</s>")},
			"pair":   []any{special("<s>"), seq("A"), special("</s>"), special("</s>"), seq("B"), special("</s>")},
			"special_tokens": map[string]any{
				"<s>":  map[string]any{"id": "<s>", "ids": []int{ids["<s>"]}, "tokens": []string{"<s>"}},
				"</s>": map[string]any{"id": "</s>", "ids": []int{ids["</s>"]}, "tokens": []string{"</s>"}},
			}},
		"model": map[string]any{"type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": false},
	}
	return fromDoc(doc)
}

var errProto = errors.New("protobuf")

// parseSentencePiece reads the fields of ModelProto that the conversion
// needs. It is a minimal protobuf wire-format reader; unknown fields are
// skipped.
func parseSentencePiece(data []byte) (*spmModel, error) {
	m := &spmModel{modelType: 1}
	err := protoFields(data, func(field int, wire int, v uint64, b []byte) error {
		switch {
		case field == 1 && wire == 2:
			p := spmPiece{typ: spmNormal}
			if err := protoFields(b, func(f, w int, v uint64, b []byte) error {
				switch {
				case f == 1 && w == 2:
					p.piece = string(b)
				case f == 2 && w == 5:
					p.score = math.Float32frombits(uint32(v))
				case f == 3 && w == 0:
					p.typ = int(v)
				}
				return nil
			}); err != nil {
				return err
			}
			m.pieces = append(m.pieces, p)
		case field == 2 && wire == 2: // TrainerSpec
			return protoFields(b, func(f, w int, v uint64, _ []byte) error {
				if f == 3 && w == 0 {
					m.modelType = int(v)
				}
				return nil
			})
		case field == 3 && wire == 2: // NormalizerSpec
			return protoFields(b, func(f, w int, _ uint64, b []byte) error {
				if f == 2 && w == 2 {
					m.charsmap = append([]byte(nil), b...)
				}
				return nil
			})
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("%w: SentencePiece model: %v", ErrCorrupt, err)
	}
	return m, nil
}

// protoFields calls fn for every field of a protobuf message. For varint
// and fixed fields v holds the value, for length-delimited fields b.
func protoFields(data []byte, fn func(field, wire int, v uint64, b []byte) error) error {
	for len(data) > 0 {
		key, n := binary.Uvarint(data)
		if n <= 0 {
			return fmt.Errorf("%w: bad key", errProto)
		}
		data = data[n:]
		field, wire := int(key>>3), int(key&7)
		var v uint64
		var b []byte
		switch wire {
		case 0:
			v, n = binary.Uvarint(data)
			if n <= 0 {
				return fmt.Errorf("%w: bad varint", errProto)
			}
			data = data[n:]
		case 1:
			if len(data) < 8 {
				return fmt.Errorf("%w: short fixed64", errProto)
			}
			v, data = binary.LittleEndian.Uint64(data), data[8:]
		case 2:
			l, n := binary.Uvarint(data)
			if n <= 0 || l > uint64(len(data)-n) {
				return fmt.Errorf("%w: bad length", errProto)
			}
			b, data = data[n:n+int(l)], data[n+int(l):]
		case 5:
			if len(data) < 4 {
				return fmt.Errorf("%w: short fixed32", errProto)
			}
			v, data = uint64(binary.LittleEndian.Uint32(data)), data[4:]
		default:
			return fmt.Errorf("%w: wire type %d", errProto, wire)
		}
		if field == 0 {
			return fmt.Errorf("%w: field 0", errProto)
		}
		if err := fn(field, wire, v, b); err != nil {
			return err
		}
	}
	return nil
}
