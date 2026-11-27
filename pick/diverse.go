package pick

import (
	"fmt"
	"math"
	"sort"

	"github.com/breskos/gopher-embed/vec"
)

// MMR selects up to k candidates by Maximal Marginal Relevance (SEL-010):
// each step takes the candidate with the highest
//
//	λ·score − (1−λ)·max cosine to the already selected ones.
//
// λ = 1 is pure score order, λ = 0 pure diversity. The result keeps the
// selection order. Candidates need vectors of equal length; ties go to the
// smaller ID.
func MMR(cands []Scored, k int, lambda float64) ([]Scored, error) {
	if lambda < 0 || lambda > 1 || math.IsNaN(lambda) {
		return nil, fmt.Errorf("%w: λ = %v, want [0, 1]", ErrInvalid, lambda)
	}
	if err := checkVectors(cands); err != nil {
		return nil, err
	}
	k = min(k, len(cands))
	unit := unitVectors(cands)
	selected := make([]Scored, 0, k)
	used := make([]bool, len(cands))
	maxSim := make([]float64, len(cands)) // max similarity to the selected ones
	for range k {
		best := -1
		var bestVal float64
		for i, c := range cands {
			if used[i] {
				continue
			}
			penalty := 0.0
			if len(selected) > 0 {
				penalty = maxSim[i]
			}
			v := lambda*c.Score - (1-lambda)*penalty
			if best < 0 || v > bestVal || (v == bestVal && c.ID < cands[best].ID) {
				best, bestVal = i, v
			}
		}
		used[best] = true
		selected = append(selected, cands[best])
		for i := range cands {
			if !used[i] {
				s := float64(vec.Dot(unit[i], unit[best]))
				if len(selected) == 1 || s > maxSim[i] {
					maxSim[i] = s
				}
			}
		}
	}
	return selected, nil
}

// unitVectors returns normalized copies, so cosine is a dot product.
func unitVectors(cands []Scored) [][]float32 {
	out := make([][]float32, len(cands))
	for i, c := range cands {
		out[i] = vec.Normalized(nil, c.Vector)
	}
	return out
}

func checkVectors(cands []Scored) error {
	for _, c := range cands {
		if len(c.Vector) == 0 || len(c.Vector) != len(cands[0].Vector) {
			return fmt.Errorf("%w: candidate %q has no vector or another dimension", ErrInvalid, c.ID)
		}
	}
	return nil
}

// Keep decides which of two near-duplicates stays (SEL-011).
type Keep int

const (
	// KeepHigherScore keeps the candidate with the higher score.
	KeepHigherScore Keep = iota
	// KeepMoreImportant keeps the more important candidate (normalized
	// importance), then the one with the higher score.
	KeepMoreImportant
	// KeepNewer keeps the more recent candidate (recency), then the one
	// with the higher score.
	KeepNewer
)

// RemoveDuplicates drops candidates whose cosine similarity to a kept
// candidate is at least threshold (SEL-011). Candidates are visited in the
// order of the keep rule, so of each group of near-duplicates the
// preferred one stays. The result is sorted by score, then ID.
//
// The threshold depends on the model: multilingual-e5-small places
// unrelated sentences much closer than paraphrase models (ADR-009).
func RemoveDuplicates(cands []Scored, threshold float64, keep Keep) ([]Scored, error) {
	if err := checkVectors(cands); err != nil {
		return nil, err
	}
	order := append([]Scored(nil), cands...)
	var primary func(Scored) float64
	switch keep {
	case KeepHigherScore:
		primary = func(s Scored) float64 { return s.Score }
	case KeepMoreImportant:
		primary = func(s Scored) float64 { return s.Importance }
	case KeepNewer:
		primary = func(s Scored) float64 { return s.Recency }
	default:
		return nil, fmt.Errorf("%w: keep rule %d", ErrInvalid, keep)
	}
	sort.SliceStable(order, func(a, b int) bool {
		pa, pb := primary(order[a]), primary(order[b])
		if pa != pb {
			return pa > pb
		}
		if order[a].Score != order[b].Score {
			return order[a].Score > order[b].Score
		}
		return order[a].ID < order[b].ID
	})
	unit := unitVectors(order)
	var kept []Scored
	var keptUnit [][]float32
	for i, c := range order {
		dup := false
		for _, k := range keptUnit {
			if float64(vec.Dot(unit[i], k)) >= threshold {
				dup = true
				break
			}
		}
		if !dup {
			kept = append(kept, c)
			keptUnit = append(keptUnit, unit[i])
		}
	}
	sortScored(kept)
	return kept, nil
}
