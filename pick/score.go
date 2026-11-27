package pick

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"time"
)

// ErrInvalid reports invalid options.
var ErrInvalid = errors.New("pick: invalid argument")

// Candidate is one item that may go into a prompt: a memory, a fact, a
// reflection. Candidates can come from any source (SEL-040); for results of
// package index, copy ID, Score and the needed metadata.
type Candidate struct {
	ID string
	// Text is what goes into the prompt; budgets count its tokens.
	Text string
	// Vector is the embedding, needed by MMR and RemoveDuplicates.
	Vector []float32
	// Similarity is the relevance to the query, usually the cosine from
	// the search.
	Similarity float64
	// Meta holds further fields by name (SEL-004): time.Time for times,
	// numbers (float64, float32, int, int64, …) for importance.
	Meta map[string]any
}

// Time returns the field as a time, if it is one.
func (c Candidate) Time(field string) (time.Time, bool) {
	t, ok := c.Meta[field].(time.Time)
	return t, ok
}

// Number returns the field as a float64, if it is a number.
func (c Candidate) Number(field string) (float64, bool) {
	switch v := c.Meta[field].(type) {
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case int32:
		return float64(v), true
	case uint8:
		return float64(v), true
	case uint:
		return float64(v), true
	}
	return 0, false
}

// Normalization brings each component to [0, 1] before weighting (SEL-003).
type Normalization int

const (
	// MinMax scales each component linearly so that the smallest value
	// among the candidates becomes 0 and the largest 1. If all values are
	// equal, the component is 1 for every candidate.
	MinMax Normalization = iota
	// Fixed maps each component from a fixed range to [0, 1] and clamps:
	// relevance from RelevanceRange, importance from ImportanceRange.
	// Recency is already in [0, 1].
	Fixed
)

// Weights of the components of the score (SEL-001).
type Weights struct {
	Relevance, Recency, Importance float64
}

// Scorer combines relevance, recency and importance:
//
//	score = w_rel·rel + w_rec·rec + w_imp·imp
//
// Recency decays exponentially with the half-life, relative to Now, which
// is the simulation time, not the system time (SEL-002). Candidates without
// a time get recency 0, without importance get importance 0.
type Scorer struct {
	Weights         Weights
	TimeField       string // metadata name of the time (SEL-004)
	ImportanceField string // metadata name of the importance (SEL-004)
	HalfLife        time.Duration
	Now             time.Time
	Normalization   Normalization
	// Ranges for Fixed normalization; zero means [0, 1].
	RelevanceRange  [2]float64
	ImportanceRange [2]float64
}

// Scored is a candidate with its score and the parts it consists of
// (SEL-005). The parts are after normalization.
type Scored struct {
	Candidate
	Relevance, Recency, Importance float64
	Score                          float64
}

func (s Scorer) validate() error {
	w := s.Weights
	for _, x := range []float64{w.Relevance, w.Recency, w.Importance} {
		if x < 0 || math.IsNaN(x) || math.IsInf(x, 0) {
			return fmt.Errorf("%w: weights must be finite and non-negative", ErrInvalid)
		}
	}
	if w.Recency > 0 && (s.TimeField == "" || s.HalfLife <= 0 || s.Now.IsZero()) {
		return fmt.Errorf("%w: recency needs TimeField, HalfLife and Now", ErrInvalid)
	}
	if w.Importance > 0 && s.ImportanceField == "" {
		return fmt.Errorf("%w: importance needs ImportanceField", ErrInvalid)
	}
	for _, r := range [][2]float64{s.RelevanceRange, s.ImportanceRange} {
		if r != [2]float64{} && !(r[0] < r[1]) {
			return fmt.Errorf("%w: range %v is empty", ErrInvalid, r)
		}
	}
	return nil
}

// Score rates all candidates and returns them sorted by score, highest
// first; equal scores are ordered by ID (SEL-041).
func (s Scorer) Score(cands []Candidate) ([]Scored, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	out := make([]Scored, len(cands))
	for i, c := range cands {
		out[i] = Scored{Candidate: c, Relevance: c.Similarity}
		if s.TimeField != "" && s.HalfLife > 0 {
			if t, ok := c.Time(s.TimeField); ok {
				age := s.Now.Sub(t)
				if age < 0 {
					age = 0
				}
				out[i].Recency = math.Exp(-math.Ln2 * float64(age) / float64(s.HalfLife))
			}
		}
		if s.ImportanceField != "" {
			out[i].Importance, _ = c.Number(s.ImportanceField)
		}
	}
	switch s.Normalization {
	case MinMax:
		minMax(out, func(x *Scored) *float64 { return &x.Relevance })
		minMax(out, func(x *Scored) *float64 { return &x.Recency })
		minMax(out, func(x *Scored) *float64 { return &x.Importance })
	case Fixed:
		rr, ir := s.RelevanceRange, s.ImportanceRange
		if rr == [2]float64{} {
			rr = [2]float64{0, 1}
		}
		if ir == [2]float64{} {
			ir = [2]float64{0, 1}
		}
		for i := range out {
			out[i].Relevance = scaleClamp(out[i].Relevance, rr)
			out[i].Importance = scaleClamp(out[i].Importance, ir)
		}
	default:
		return nil, fmt.Errorf("%w: normalization %d", ErrInvalid, s.Normalization)
	}
	w := s.Weights
	for i := range out {
		x := &out[i]
		x.Score = w.Relevance*x.Relevance + w.Recency*x.Recency + w.Importance*x.Importance
	}
	sortScored(out)
	return out, nil
}

func minMax(xs []Scored, field func(*Scored) *float64) {
	if len(xs) == 0 {
		return
	}
	lo, hi := math.Inf(1), math.Inf(-1)
	for i := range xs {
		v := *field(&xs[i])
		lo, hi = math.Min(lo, v), math.Max(hi, v)
	}
	for i := range xs {
		p := field(&xs[i])
		if hi == lo {
			*p = 1
		} else {
			*p = (*p - lo) / (hi - lo)
		}
	}
}

func scaleClamp(v float64, r [2]float64) float64 {
	return math.Max(0, math.Min(1, (v-r[0])/(r[1]-r[0])))
}

// sortScored orders by score, then ID (SEL-041).
func sortScored(xs []Scored) {
	sort.SliceStable(xs, func(a, b int) bool {
		if xs[a].Score != xs[b].Score {
			return xs[a].Score > xs[b].Score
		}
		return xs[a].ID < xs[b].ID
	})
}
