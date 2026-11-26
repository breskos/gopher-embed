// Package testcorpus loads the shared German test data in testdata/de:
// the tokenizer corpus (TOK-031) and the similarity triples (ENC-053).
//
// The same files are read by scripts/reference/generate.py, so Go tests and
// the reference values always refer to the same texts by ID.
package testcorpus

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// Case is one entry of the tokenizer corpus.
type Case struct {
	ID       string `json:"id"`
	Category string `json:"category"`
	// Text is the input. Exactly one of Text and Hex is set; Hex is used for
	// byte sequences that are not valid UTF-8 and cannot be stored in JSON.
	Text string `json:"text"`
	Hex  string `json:"hex"`
	// Repeat > 1 repeats the input to build very long texts.
	Repeat int `json:"repeat"`
}

// Bytes returns the raw input of the case.
func (c Case) Bytes() ([]byte, error) {
	var b []byte
	if c.Hex != "" {
		var err error
		if b, err = hex.DecodeString(c.Hex); err != nil {
			return nil, fmt.Errorf("case %s: %w", c.ID, err)
		}
	} else {
		b = []byte(c.Text)
	}
	if c.Repeat > 1 {
		b = bytes.Repeat(b, c.Repeat)
	}
	return b, nil
}

// Triple is one entry of the similarity set: query must be more similar to
// Similar than to Dissimilar. Some dissimilar sentences share words with the
// query on purpose (hard negatives).
type Triple struct {
	ID         string `json:"id"`
	Query      string `json:"query"`
	Similar    string `json:"similar"`
	Dissimilar string `json:"dissimilar"`
}

// Dir returns the absolute path of testdata/de in the module root.
func Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "de")
}

// Corpus loads testdata/de/corpus.jsonl.
func Corpus() ([]Case, error) {
	return readJSONL[Case](filepath.Join(Dir(), "corpus.jsonl"))
}

// Similarity loads testdata/de/similarity.jsonl.
func Similarity() ([]Triple, error) {
	return readJSONL[Triple](filepath.Join(Dir(), "similarity.jsonl"))
}

func readJSONL[T any](path string) ([]T, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []T
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	line := 0
	for sc.Scan() {
		line++
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var v T
		dec := json.NewDecoder(strings.NewReader(sc.Text()))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&v); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		out = append(out, v)
	}
	return out, sc.Err()
}
