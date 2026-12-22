package testcorpus

import (
	"bufio"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// ReferenceDir returns the absolute path of testdata/reference.
func ReferenceDir() string {
	return filepath.Join(Dir(), "..", "reference")
}

// TinyModelDir returns the absolute path of testdata/tinymodel.
func TinyModelDir() string {
	return filepath.Join(Dir(), "..", "tinymodel")
}

// TokenizeMeta describes a tokenizer reference file (docs/adr/006-reference-data.md).
type TokenizeMeta struct {
	Model      string            `json:"model"`
	Revision   string            `json:"revision"`
	OffsetUnit string            `json:"offset_unit"`
	Versions   map[string]string `json:"versions"`
}

// TokenizeRow is the expected encoding of one corpus case. Offsets are in
// Unicode code points of the case text after invalid UTF-8 was replaced by
// U+FFFD.
type TokenizeRow struct {
	ID            string   `json:"id"`
	IDs           []int    `json:"ids"`
	Tokens        []string `json:"tokens"`
	TypeIDs       []int    `json:"type_ids"`
	AttentionMask []int    `json:"attention_mask"`
	Offsets       [][2]int `json:"offsets"`
	// Text is the input for rows that are not corpus cases.
	Text string `json:"text"`
	// Decoded is tokenizer.decode(ids) with special tokens skipped.
	Decoded string `json:"decoded"`
	// Error is set instead of the fields above when the reference failed,
	// for example because a truncation strategy could not be satisfied.
	Error string `json:"error"`
}

// TokenizeReference loads testdata/reference/tokenize/<name>.jsonl.gz.
func TokenizeReference(name string) (TokenizeMeta, []TokenizeRow, error) {
	path := filepath.Join(ReferenceDir(), "tokenize", name+".jsonl.gz")
	f, err := os.Open(path)
	if err != nil {
		return TokenizeMeta{}, nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return TokenizeMeta{}, nil, fmt.Errorf("%s: %w", path, err)
	}
	sc := bufio.NewScanner(gz)
	sc.Buffer(make([]byte, 0, 1<<16), 16<<20)
	var meta TokenizeMeta
	var rows []TokenizeRow
	first := true
	for sc.Scan() {
		if first {
			first = false
			var head struct {
				Meta *TokenizeMeta `json:"meta"`
			}
			if err := json.Unmarshal(sc.Bytes(), &head); err != nil || head.Meta == nil {
				return meta, nil, fmt.Errorf("%s: first line is not a meta record", path)
			}
			meta = *head.Meta
			continue
		}
		var r TokenizeRow
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return meta, nil, fmt.Errorf("%s: %w", path, err)
		}
		rows = append(rows, r)
	}
	return meta, rows, sc.Err()
}

// EmbedMeta describes an embedding reference directory.
type EmbedMeta struct {
	Model        string            `json:"model"`
	Revision     string            `json:"revision"`
	IDs          []string          `json:"ids"`
	Dim          int               `json:"dim"`
	Count        int               `json:"count"`
	MaxSeqLength int               `json:"max_seq_length"`
	Modules      []string          `json:"modules"`
	Versions     map[string]string `json:"versions"`
}

// EmbedReference loads meta.json and vectors.f32.gz from dir. The vectors
// are returned in the order of meta.IDs.
func EmbedReference(dir string) (EmbedMeta, [][]float32, error) {
	var meta EmbedMeta
	b, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		return meta, nil, err
	}
	if err := json.Unmarshal(b, &meta); err != nil {
		return meta, nil, fmt.Errorf("%s: %w", dir, err)
	}
	if meta.Count != len(meta.IDs) || meta.Dim <= 0 {
		return meta, nil, fmt.Errorf("%s: inconsistent meta (count %d, ids %d, dim %d)", dir, meta.Count, len(meta.IDs), meta.Dim)
	}
	f, err := os.Open(filepath.Join(dir, "vectors.f32.gz"))
	if err != nil {
		return meta, nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return meta, nil, err
	}
	raw, err := io.ReadAll(gz)
	if err != nil {
		return meta, nil, err
	}
	if len(raw) != meta.Count*meta.Dim*4 {
		return meta, nil, fmt.Errorf("%s: %d bytes of vectors, want %d", dir, len(raw), meta.Count*meta.Dim*4)
	}
	vecs := make([][]float32, meta.Count)
	for i := range vecs {
		v := make([]float32, meta.Dim)
		for j := range v {
			off := (i*meta.Dim + j) * 4
			v[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[off:]))
		}
		vecs[i] = v
	}
	return meta, vecs, nil
}

// SkipOrFail skips a test that needs a model file which is not available,
// or fails it if GOPHER_EMBED_REQUIRE_MODELS is set (as in CI), so that
// reference tests cannot pass by being skipped.
func SkipOrFail(t interface {
	Helper()
	Skipf(string, ...any)
	Fatalf(string, ...any)
}, format string, args ...any) {
	t.Helper()
	if os.Getenv("GOPHER_EMBED_REQUIRE_MODELS") != "" {
		t.Fatalf(format+" (GOPHER_EMBED_REQUIRE_MODELS is set)", args...)
	}
	t.Skipf(format, args...)
}

// Model is a pinned Hugging Face model used in reference tests.
type Model struct {
	Slug     string // name of the reference files
	Repo     string
	Revision string
}

// CandidateModels are the models with checked-in reference values
// (ADR-003). Keep in sync with scripts/reference/generate.py.
var CandidateModels = []Model{
	{"multilingual-e5-small", "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"},
	{"paraphrase-multilingual-minilm-l12-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"},
}

// GPT2 is the byte-level BPE reference for TOK-014 (MIT license); only its
// tokenizer.json is used.
var GPT2 = Model{"gpt2", "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"}

// File returns the path of a file of the model in the Hugging Face cache
// layout (models--org--name/snapshots/<revision>/<file>) below
// $GOPHER_EMBED_HF_CACHE, $HF_HOME/hub or ~/.cache/huggingface/hub. It
// returns "" if the file does not exist; tests then skip (NFA-031: model
// files are cached, never checked in).
func (m Model) File(name string) string {
	var roots []string
	if d := os.Getenv("GOPHER_EMBED_HF_CACHE"); d != "" {
		roots = append(roots, d)
	}
	if d := os.Getenv("HF_HOME"); d != "" {
		roots = append(roots, filepath.Join(d, "hub"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		roots = append(roots, filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	dir := "models--" + strings.ReplaceAll(m.Repo, "/", "--")
	for _, root := range roots {
		p := filepath.Join(root, dir, "snapshots", m.Revision, name)
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// NLIModel is the NLI model of OFE-04 (DeBERTa-v2 architecture, MIT
// license). Keep in sync with NLI_MODEL in scripts/reference/generate.py.
var NLIModel = Model{"mdeberta-v3-base-xnli", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"}

// NLIMeta describes the NLI reference file of a model.
type NLIMeta struct {
	Model        string   `json:"model"`
	Revision     string   `json:"revision"`
	Labels       []string `json:"labels"`
	Pairs        int      `json:"pairs"`
	Accuracy     float64  `json:"accuracy"`
	Precision    float64  `json:"precision"`
	Recall       float64  `json:"recall"`
	F1           float64  `json:"f1"`
	HiddenPair   int      `json:"hidden_pair"`
	HiddenLayers []int    `json:"hidden_layers"`
}

// NLIRow is one sentence pair with its gold label (1 = paraphrase), the
// token IDs of the Python tokenizer and the logits of transformers.
type NLIRow struct {
	ID        int       `json:"id"`
	Sentence1 string    `json:"sentence1"`
	Sentence2 string    `json:"sentence2"`
	Label     int       `json:"label"`
	IDs       []int     `json:"ids"`
	Logits    []float64 `json:"logits"`
}

// NLIReference reads testdata/reference/nli/<slug>/pawsx-de.jsonl.gz
// (German PAWS-X test pairs).
func NLIReference(slug string) (NLIMeta, []NLIRow, error) {
	path := filepath.Join(ReferenceDir(), "nli", slug, "pawsx-de.jsonl.gz")
	f, err := os.Open(path)
	if err != nil {
		return NLIMeta{}, nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return NLIMeta{}, nil, fmt.Errorf("%s: %w", path, err)
	}
	sc := bufio.NewScanner(gz)
	sc.Buffer(make([]byte, 0, 1<<16), 16<<20)
	var meta NLIMeta
	var rows []NLIRow
	for first := true; sc.Scan(); first = false {
		if first {
			var head struct {
				Meta *NLIMeta `json:"meta"`
			}
			if err := json.Unmarshal(sc.Bytes(), &head); err != nil || head.Meta == nil {
				return meta, nil, fmt.Errorf("%s: first line is not a meta record", path)
			}
			meta = *head.Meta
			continue
		}
		var r NLIRow
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return meta, nil, fmt.Errorf("%s: %w", path, err)
		}
		rows = append(rows, r)
	}
	return meta, rows, sc.Err()
}

// ReadF32Gz reads a gzip-compressed little-endian float32 array.
func ReadF32Gz(path string) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	data, err := io.ReadAll(gz)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(data)%4 != 0 {
		return nil, fmt.Errorf("%s: %d bytes is not a float32 array", path, len(data))
	}
	out := make([]float32, len(data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return out, nil
}

// BGEReranker is the large reranker of RNK-001 (XLM-R large architecture,
// Apache-2.0). Keep in sync with scripts/experiment/rerank/reference.py
// and the rerank package.
var BGEReranker = Model{"bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"}

// MMARCOReranker is the small reranker of RNK-001 (XLM-R architecture,
// 12 layers of width 384, Apache-2.0). Keep in sync with scripts/experiment/rerank/reference.py
// and the rerank package.
var MMARCOReranker = Model{"mmarco-mminilmv2-l12-h384-v1", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825"}

// RerankPair is one (query, passage) pair of a reranker reference file with
// the token IDs of the Python tokenizer and the logits of transformers.
type RerankPair struct {
	Query   string    `json:"query"`
	Passage string    `json:"passage"`
	IDs     []int     `json:"ids"`
	Logits  []float64 `json:"logits"`
}

// RerankMeta describes a reranker reference file.
type RerankMeta struct {
	Model        string            `json:"model"`
	Revision     string            `json:"revision"`
	NumLabels    int               `json:"num_labels"`
	Architecture string            `json:"architecture"`
	Versions     map[string]string `json:"versions"`
}

// RerankReference reads testdata/reference/rerank/<slug>.json.
func RerankReference(slug string) (RerankMeta, []RerankPair, error) {
	path := filepath.Join(ReferenceDir(), "rerank", slug+".json")
	b, err := os.ReadFile(path)
	if err != nil {
		return RerankMeta{}, nil, err
	}
	var doc struct {
		Meta  RerankMeta   `json:"meta"`
		Pairs []RerankPair `json:"pairs"`
	}
	if err := json.Unmarshal(b, &doc); err != nil {
		return RerankMeta{}, nil, fmt.Errorf("%s: %w", path, err)
	}
	return doc.Meta, doc.Pairs, nil
}
