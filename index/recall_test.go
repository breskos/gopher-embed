package index_test

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode"

	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/index"
	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/tokenize"
)

// paraphrases is a retrieval set made from the German PAWS-X test pairs of
// the NLI reference. All sentences are documents. A query is a sentence with
// at least one paraphrase; its paraphrases are the relevant documents, and
// the query sentence itself is not counted as a hit. Pairs that are no
// paraphrases stay in as hard negatives: they share almost all words.
type paraphrases struct {
	docs     []string
	queries  []int          // positions in docs
	relevant []map[int]bool // per query
}

func loadParaphrases(t *testing.T) paraphrases {
	t.Helper()
	_, rows, err := testcorpus.NLIReference(testcorpus.NLIModel.Slug)
	if err != nil {
		t.Fatal(err)
	}
	var p paraphrases
	doc, query := map[string]int{}, map[int]int{}
	add := func(s string) int {
		i, ok := doc[s]
		if !ok {
			i = len(p.docs)
			doc[s] = i
			p.docs = append(p.docs, s)
		}
		return i
	}
	for _, r := range rows {
		a, b := add(r.Sentence1), add(r.Sentence2)
		if r.Label != 1 || a == b {
			continue
		}
		q, ok := query[a]
		if !ok {
			q = len(p.queries)
			query[a] = q
			p.queries = append(p.queries, a)
			p.relevant = append(p.relevant, map[int]bool{})
		}
		p.relevant[q][b] = true
	}
	return p
}

// score returns hit@1, hit@10 and MRR@10 of rankings of document positions.
func (p paraphrases) score(ranking func(q int) []int) (hit1, hit10, mrr float64) {
	for q, self := range p.queries {
		rank := 0
		for _, d := range ranking(q) {
			if d == self {
				continue
			}
			rank++
			if rank > 10 {
				break
			}
			if p.relevant[q][d] {
				if rank == 1 {
					hit1++
				}
				hit10++
				mrr += 1 / float64(rank)
				break
			}
		}
	}
	n := float64(len(p.queries))
	return hit1 / n, hit10 / n, mrr / n
}

// wordOverlap ranks the documents by the Jaccard similarity of their word
// sets, the simplest search without a model.
func (p paraphrases) wordOverlap() func(q int) []int {
	sets := make([]map[string]bool, len(p.docs))
	for i, d := range p.docs {
		sets[i] = map[string]bool{}
		for _, w := range strings.FieldsFunc(strings.ToLower(d), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
			sets[i][w] = true
		}
	}
	return func(q int) []int {
		self := sets[p.queries[q]]
		sim, order := make([]float64, len(sets)), make([]int, len(sets))
		for i, s := range sets {
			common := 0
			for w := range self {
				if s[w] {
					common++
				}
			}
			sim[i] = float64(common) / float64(max(len(self)+len(s)-common, 1))
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int {
			switch {
			case sim[a] > sim[b]:
				return -1
			case sim[a] < sim[b]:
				return 1
			}
			return 0
		})
		return order[:11]
	}
}

// IDX-022 and retrieval quality on real embeddings: the default model
// embeds the German sentences of loadParaphrases. The graph with default
// settings must find at least 95 % of the exact top 10. The other figures
// are logged for docs/performance.md. Skipped without the model file.
func TestRecallRealEmbeddings(t *testing.T) {
	cm := testcorpus.CandidateModels[0]
	path := cm.File("model.safetensors")
	if path == "" {
		testcorpus.SkipOrFail(t, "model.safetensors of %s@%s not in the Hugging Face cache", cm.Repo, cm.Revision)
	}
	dir := filepath.Dir(path)
	m, err := encoder.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	p := loadParaphrases(t)
	embed := func(prefix string, texts []string) [][]float32 {
		var out [][]float32
		for i := 0; i < len(texts); i += 64 {
			var in []encoder.Input
			for _, s := range texts[i:min(i+64, len(texts))] {
				in = append(in, encoder.Input{IDs: tok.Encode(prefix + s).IDs})
			}
			vs, err := m.Embed(context.Background(), in)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, vs...)
		}
		return out
	}
	queries := make([]string, len(p.queries))
	for i, d := range p.queries {
		queries[i] = p.docs[d]
	}
	start := time.Now()
	dv, qv := embed("passage: ", p.docs), embed("query: ", queries)
	t.Logf("%d sentences, %d queries, embedded in %v", len(p.docs), len(queries), time.Since(start).Round(time.Millisecond))

	search := func(o index.Options) [][]int {
		o.ModelID, o.Dim = "m", m.Dim()
		ix, err := index.New(o)
		if err != nil {
			t.Fatal(err)
		}
		es := make([]index.Entry, len(dv))
		for i, v := range dv {
			es[i] = index.Entry{ID: fmt.Sprint(i), Vector: v}
		}
		if err := ix.Upsert("n", es...); err != nil {
			t.Fatal(err)
		}
		out := make([][]int, len(qv))
		for q, v := range qv {
			hits, err := ix.Search(index.Query{Vector: v, Namespaces: []string{"n"}, K: 11})
			if err != nil {
				t.Fatal(err)
			}
			for _, h := range hits {
				var d int
				if _, err := fmt.Sscan(h.ID, &d); err != nil {
					t.Fatal(err)
				}
				out[q] = append(out[q], d)
			}
		}
		return out
	}
	recall := func(want, got [][]int) float64 {
		hit, total := 0, 0
		for q := range want {
			for _, d := range want[q][:10] {
				if slices.Contains(got[q][:min(10, len(got[q]))], d) {
					hit++
				}
			}
			total += 10
		}
		return float64(hit) / float64(total)
	}
	report := func(name string, ranking func(int) []int) {
		h1, h10, mrr := p.score(ranking)
		t.Logf("%-24s hit@1 %.4f  hit@10 %.4f  MRR@10 %.4f", name, h1, h10, mrr)
	}

	report("word overlap", p.wordOverlap())
	exact := search(index.Options{ApproximateFrom: -1})
	report("exact float32", func(q int) []int { return exact[q] })
	quant := search(index.Options{ApproximateFrom: -1, Storage: index.Int8})
	report("exact int8", func(q int) []int { return quant[q] })
	t.Logf("%-24s recall@10 %.4f", "exact int8", recall(exact, quant))
	for _, ef := range []int{12, 48, 0} { // 0: default
		o := index.Options{ApproximateFrom: 1}
		o.HNSW.EfSearch = ef
		approx := search(o)
		name := fmt.Sprintf("graph, ef %d", ef)
		if ef == 0 {
			name = "graph, default ef"
		}
		r := recall(exact, approx)
		report(name, func(q int) []int { return approx[q] })
		t.Logf("%-24s recall@10 %.4f", name, r)
		if ef == 0 && r < 0.95 {
			t.Errorf("recall@10 = %.4f at default settings, want ≥ 0.95", r)
		}
	}
}
