package summarize

import (
	"fmt"
	"math"
	"sort"
	"strconv"

	"github.com/breskos/gopher-embed/pick"
)

// Item is a sentence or entry to choose from for a summary.
type Item struct {
	Text   string
	Vector []float32
	// Weight multiplies the centrality (SUM-023): importance or recency
	// factors. Zero or negative weights exclude the item; 0 means 1.
	Weight float64
}

// SummaryOptions configure Summarize.
type SummaryOptions struct {
	// MaxItems limits the number of items; 0 means no limit.
	MaxItems int
	// MaxTokens limits the total token count (SUM-021, as SEL-020); nil
	// Count means whitespace-separated words, 0 means no limit.
	MaxTokens int
	Count     func(string) int
	// Diverse selects with maximal marginal relevance (SUM-024): λ weighs
	// centrality against novelty and must be in [0, 1]. With Diverse, 0
	// means the default 0.7.
	Diverse bool
	Lambda  float64
	// Damping is the TextRank damping factor (SUM-020); 0 means 0.85.
	Damping float64
	// MinSimilarity drops graph edges below it; edges are cosine
	// similarities clipped at 0.
	MinSimilarity float64
}

// Summary is the result: the chosen items in their original order
// (SUM-022).
type Summary struct {
	// Indexes are positions in the input, ascending.
	Indexes []int
	Texts   []string
	// Scores are the centralities of the chosen items, aligned with Indexes.
	Scores []float64
}

// Summarize chooses the most central items with TextRank (SUM-020): an
// item is central if central items are similar to it. The choice is then
// limited by item count and token budget, optionally diversified (SUM-024),
// and returned in the original order (SUM-022).
func Summarize(items []Item, opts SummaryOptions) (Summary, error) {
	var out Summary
	if len(items) == 0 {
		return out, nil
	}
	vs := make([][]float32, len(items))
	for i, it := range items {
		vs[i] = it.Vector
	}
	if err := checkVectors(vs); err != nil {
		return out, err
	}
	if math.IsNaN(opts.Lambda) || opts.Lambda < 0 || opts.Lambda > 1 {
		return out, fmt.Errorf("%w: lambda %v, want [0, 1]", ErrInvalid, opts.Lambda)
	}
	if opts.Damping < 0 || opts.Damping >= 1 {
		return out, fmt.Errorf("%w: damping %v, want [0, 1)", ErrInvalid, opts.Damping)
	}
	if opts.MaxItems < 0 || opts.MaxTokens < 0 {
		return out, fmt.Errorf("%w: negative limit", ErrInvalid)
	}
	damping := opts.Damping
	if damping == 0 {
		damping = 0.85
	}
	count := opts.Count
	if count == nil {
		count = wordCount
	}
	scores := TextRank(vs, damping, opts.MinSimilarity)
	for i := range scores {
		w := items[i].Weight
		if w == 0 {
			w = 1
		}
		scores[i] = math.Max(w, 0) * scores[i]
	}

	// Order by score, then by position, so that ties are deterministic.
	order := make([]int, len(items))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]] > scores[order[b]] })

	if opts.Diverse {
		cands := make([]pick.Scored, 0, len(items))
		for _, i := range order {
			if scores[i] <= 0 {
				continue
			}
			cands = append(cands, pick.Scored{
				Candidate: pick.Candidate{ID: strconv.Itoa(i), Text: items[i].Text, Vector: items[i].Vector},
				Score:     scores[i], Relevance: scores[i],
			})
		}
		lambda := opts.Lambda
		if lambda == 0 {
			lambda = 0.7 // 0 means the default here; pure diversity is not offered
		}
		// MMR orders all candidates; the limits below cut the list.
		mmr, err := pick.MMR(cands, len(cands), lambda)
		if err != nil {
			return out, err
		}
		order = order[:0]
		for _, c := range mmr {
			i, _ := strconv.Atoi(c.ID)
			order = append(order, i)
		}
	}

	var chosen []int
	tokens := 0
	for _, i := range order {
		if scores[i] <= 0 {
			continue
		}
		if opts.MaxItems > 0 && len(chosen) >= opts.MaxItems {
			break
		}
		c := count(items[i].Text)
		if opts.MaxTokens > 0 && tokens+c > opts.MaxTokens {
			continue // a shorter item may still fit
		}
		tokens += c
		chosen = append(chosen, i)
	}
	sort.Ints(chosen)
	for _, i := range chosen {
		out.Indexes = append(out.Indexes, i)
		out.Texts = append(out.Texts, items[i].Text)
		out.Scores = append(out.Scores, scores[i])
	}
	return out, nil
}

// TextRank returns the TextRank score of every vector (SUM-020): the
// stationary distribution of a random walk on the similarity graph, where
// the walk follows an edge with probability damping and jumps anywhere
// otherwise. Edges are cosine similarities clipped at 0 and smaller than
// minSimilarity dropped. Scores sum to 1; the computation is deterministic.
func TextRank(vs [][]float32, damping, minSimilarity float64) []float64 {
	n := len(vs)
	if n == 0 {
		return nil
	}
	w := make([][]float64, n)
	out := make([]float64, n)
	for i := range w {
		w[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			s := cosine(vs[i], vs[j])
			if s <= 0 || s < minSimilarity {
				continue
			}
			w[i][j], w[j][i] = s, s
			out[i] += s
			out[j] += s
		}
	}
	scores := make([]float64, n)
	for i := range scores {
		scores[i] = 1 / float64(n)
	}
	next := make([]float64, n)
	for iter := 0; iter < 200; iter++ {
		for i := range next {
			next[i] = (1 - damping) / float64(n)
		}
		for j := 0; j < n; j++ {
			if out[j] == 0 {
				// A node without edges spreads its score evenly.
				for i := range next {
					next[i] += damping * scores[j] / float64(n)
				}
				continue
			}
			for i := 0; i < n; i++ {
				if w[j][i] > 0 {
					next[i] += damping * scores[j] * w[j][i] / out[j]
				}
			}
		}
		var diff float64
		for i := range next {
			diff += math.Abs(next[i] - scores[i])
		}
		scores, next = next, scores
		if diff < 1e-10 {
			break
		}
	}
	return scores
}

// wordCount counts white-space separated words.
func wordCount(s string) int {
	n, in := 0, false
	for _, r := range s {
		space := r == ' ' || r == '\t' || r == '\n' || r == '\r'
		if !space && !in {
			n++
		}
		in = !space
	}
	return n
}
