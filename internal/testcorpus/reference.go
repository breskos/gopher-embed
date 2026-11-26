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
