// Package qualityset holds German sentences and the comparison used to
// check quantized models against their float32 originals (ENC-042,
// ENC-043). The sentences are a copy of the test corpus (testdata/de),
// embedded so that the CLI works without the repository.
package qualityset

import (
	_ "embed"
	"math"
	"sort"
	"strings"
)

//go:embed de.txt
var raw string

// Texts returns the German quality sentences.
func Texts() []string {
	return strings.Split(strings.TrimSpace(raw), "\n")
}

// Report compares two embeddings of the same texts.
type Report struct {
	MeanCosine, MinCosine float64
	// RecallLoss is 1 minus the mean recall@10 of the nearest neighbours
	// under b, measured against the neighbours under a.
	RecallLoss float64
}

// Thresholds of ENC-042.
const (
	MinMeanCosine = 0.99
	MinMinCosine  = 0.97
	MaxRecallLoss = 0.02
)

// OK reports whether r meets ENC-042.
func (r Report) OK() bool {
	return r.MeanCosine >= MinMeanCosine && r.MinCosine >= MinMinCosine && r.RecallLoss <= MaxRecallLoss
}

func cosine(a, b []float32) float64 {
	var d, na, nb float64
	for i := range a {
		d += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return d / math.Sqrt(na*nb)
}

// Compare measures how close b is to a (ENC-042). a and b must have the
// same length; neighbours are searched among the vectors themselves.
func Compare(a, b [][]float32) Report {
	r := Report{MinCosine: 1}
	if len(a) == 0 {
		return r
	}
	for i := range a {
		c := cosine(a[i], b[i])
		r.MeanCosine += c
		r.MinCosine = math.Min(r.MinCosine, c)
	}
	r.MeanCosine /= float64(len(a))
	if len(a) < 2 {
		return r
	}
	var recall float64
	for q := range a {
		ta, tb := top10(a, q), top10(b, q)
		hit := 0
		for i := range tb {
			if ta[i] {
				hit++
			}
		}
		recall += float64(hit) / float64(len(ta))
	}
	r.RecallLoss = 1 - recall/float64(len(a))
	return r
}

// top10 returns the ten nearest neighbours of vs[q] by cosine, ties broken
// by index.
func top10(vs [][]float32, q int) map[int]bool {
	type cand struct {
		i int
		s float64
	}
	cs := make([]cand, 0, len(vs)-1)
	for i := range vs {
		if i != q {
			cs = append(cs, cand{i, cosine(vs[q], vs[i])})
		}
	}
	sort.SliceStable(cs, func(x, y int) bool { return cs[x].s > cs[y].s })
	out := map[int]bool{}
	for _, c := range cs[:min(10, len(cs))] {
		out[c.i] = true
	}
	return out
}
