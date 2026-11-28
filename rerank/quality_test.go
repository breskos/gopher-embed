package rerank

import (
	"bufio"
	"context"
	"encoding/json"
	"math"
	"os"
	"sort"
	"testing"
	"time"
)

// TestQualityEval measures nDCG@10 and MRR@10 of both rerankers on an
// evaluation file, one query per line:
//
//	{"query": "...", "candidates": [{"text": "...", "label": 0 or 1}, ...]}
//
// It runs only when GOPHER_EMBED_EVAL names such a file (the GermanDPR set
// is derived from CC-BY-4.0 data and is not checked in); the model packages
// are read from GOPHER_EMBED_RERANK_ROOT (default: models). The results are
// logged, not asserted. The Large model needs more than the default test
// timeout for the full set: run with -timeout 6h.
func TestQualityEval(t *testing.T) {
	path := os.Getenv("GOPHER_EMBED_EVAL")
	if path == "" {
		t.Skip("set GOPHER_EMBED_EVAL to a JSON lines evaluation file")
	}
	root := os.Getenv("GOPHER_EMBED_RERANK_ROOT")
	if root == "" {
		root = "models"
	}
	queries := readEval(t, path)
	for _, size := range []Size{Small, Large} {
		r, err := Setup(context.Background(), root, size)
		if err != nil {
			t.Fatal(err)
		}
		var ndcg, mrr float64
		var pairs int
		start := time.Now()
		for _, q := range queries {
			texts := make([]string, len(q.Candidates))
			labels := make([]int, len(q.Candidates))
			for i, c := range q.Candidates {
				texts[i] = c.Text
				labels[i] = c.Label
			}
			scores, err := r.Score(context.Background(), q.Query, texts)
			if err != nil {
				t.Fatal(err)
			}
			pairs += len(texts)
			ndcg += ndcgAt10(scores, labels)
			mrr += mrrAt10(scores, labels)
		}
		elapsed := time.Since(start)
		n := float64(len(queries))
		t.Logf("%s: queries %d, nDCG@10 %.4f, MRR@10 %.4f, %.1f ms per pair",
			size, len(queries), ndcg/n, mrr/n, float64(elapsed)/float64(pairs)/float64(time.Millisecond))
	}
}

type evalCandidate struct {
	Text  string `json:"text"`
	Label int    `json:"label"`
}

type evalQuery struct {
	Query      string          `json:"query"`
	Candidates []evalCandidate `json:"candidates"`
}

func readEval(t *testing.T, path string) []evalQuery {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []evalQuery
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var q evalQuery
		if err := json.Unmarshal(sc.Bytes(), &q); err != nil {
			t.Fatal(err)
		}
		out = append(out, q)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

// order returns the indexes of scores sorted by descending score, the top k.
func order(scores []float32, k int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return scores[idx[a]] > scores[idx[b]] })
	if len(idx) > k {
		idx = idx[:k]
	}
	return idx
}

// ndcgAt10 uses gain 2^label - 1, as the Python experiment does.
func ndcgAt10(scores []float32, labels []int) float64 {
	var dcg float64
	for r, i := range order(scores, 10) {
		dcg += float64(int(1)<<labels[i]-1) / math.Log2(float64(r+2))
	}
	ideal := append([]int(nil), labels...)
	sort.Sort(sort.Reverse(sort.IntSlice(ideal)))
	var idcg float64
	for r := range min(10, len(ideal)) {
		idcg += float64(int(1)<<ideal[r]-1) / math.Log2(float64(r+2))
	}
	if idcg == 0 {
		return 0
	}
	return dcg / idcg
}

func mrrAt10(scores []float32, labels []int) float64 {
	for r, i := range order(scores, 10) {
		if labels[i] > 0 {
			return 1 / float64(r+1)
		}
	}
	return 0
}
