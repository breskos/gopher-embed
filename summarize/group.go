package summarize

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/breskos/gopher-embed/vec"
)

// ErrInvalid reports invalid options or arguments.
var ErrInvalid = errors.New("summarize: invalid argument")

// Linkage decides how the similarity of two groups is measured when
// groups are merged (SUM-010, SUM-011).
type Linkage int

const (
	// Single links two groups by their most similar members: groups grow
	// along chains of similar entries (SUM-010 threshold grouping).
	Single Linkage = iota
	// Average links by the mean similarity of all member pairs (SUM-011).
	Average
)

// GroupOptions configure Group.
type GroupOptions struct {
	// Linkage is Single or Average.
	Linkage Linkage
	// Threshold is the cosine similarity from which two groups are merged,
	// in [-1, 1]. Entries more similar than the threshold share a group.
	Threshold float64
	// MaxGroups, if positive, merges groups further until at most this
	// many remain, even below Threshold (SUM-011 abort by number).
	MaxGroups int
}

// Cluster is a set of similar entries (SUM-012).
type Cluster struct {
	// Members are the indexes of the entries, ascending.
	Members []int
	// Centroid is the mean vector of the members.
	Centroid []float32
	// Medoid is the member most similar to all others (ties: lowest index).
	Medoid int
	// Coherence is the mean cosine similarity of all member pairs; 1 for a
	// group of one.
	Coherence float64
}

// Group clusters the vectors deterministically (SUM-010, SUM-011): the
// same input always gives the same groups, sorted by their lowest member.
// Vectors must have equal length and be non-empty; zero vectors are
// similar to nothing.
func Group(vs [][]float32, opts GroupOptions) ([]Cluster, error) {
	if err := checkVectors(vs); err != nil {
		return nil, err
	}
	if math.IsNaN(opts.Threshold) || opts.Threshold < -1 || opts.Threshold > 1 {
		return nil, fmt.Errorf("%w: threshold %v, want [-1, 1]", ErrInvalid, opts.Threshold)
	}
	if opts.MaxGroups < 0 {
		return nil, fmt.Errorf("%w: MaxGroups %d", ErrInvalid, opts.MaxGroups)
	}
	if opts.Linkage != Single && opts.Linkage != Average {
		return nil, fmt.Errorf("%w: linkage %d", ErrInvalid, opts.Linkage)
	}
	n := len(vs)
	if n == 0 {
		return nil, nil
	}
	// sim is the matrix of cluster similarities, indexed by the lowest
	// entry of each cluster; size[] and the active flags track clusters.
	sim := make([][]float64, n)
	for i := range sim {
		sim[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			sim[i][j] = cosine(vs[i], vs[j])
			sim[j][i] = sim[i][j]
		}
	}
	size := make([]int, n)
	members := make([][]int, n)
	for i := range size {
		size[i] = 1
		members[i] = []int{i}
	}
	active := n
	for active > 1 {
		bi, bj, best := -1, -1, math.Inf(-1)
		for i := 0; i < n; i++ {
			if members[i] == nil {
				continue
			}
			for j := i + 1; j < n; j++ {
				if members[j] == nil {
					continue
				}
				if sim[i][j] > best {
					bi, bj, best = i, j, sim[i][j]
				}
			}
		}
		tooMany := opts.MaxGroups > 0 && active > opts.MaxGroups
		if !tooMany && best < opts.Threshold {
			break
		}
		// Merge bj into bi: the new similarity of bi to every other cluster
		// k follows the linkage (Lance-Williams update).
		for k := 0; k < n; k++ {
			if members[k] == nil || k == bi || k == bj {
				continue
			}
			var v float64
			switch opts.Linkage {
			case Single:
				v = math.Max(sim[bi][k], sim[bj][k])
			case Average:
				v = (float64(size[bi])*sim[bi][k] + float64(size[bj])*sim[bj][k]) /
					float64(size[bi]+size[bj])
			}
			sim[bi][k], sim[k][bi] = v, v
		}
		members[bi] = append(members[bi], members[bj]...)
		sort.Ints(members[bi])
		size[bi] += size[bj]
		members[bj] = nil
		active--
	}
	var groups []Cluster
	for i := 0; i < n; i++ {
		if members[i] == nil {
			continue
		}
		groups = append(groups, describe(vs, members[i]))
	}
	return groups, nil
}

// describe computes the statistics of one group.
func describe(vs [][]float32, idx []int) Cluster {
	sub := make([][]float32, len(idx))
	for k, i := range idx {
		sub[k] = vs[i]
	}
	g := Cluster{Members: append([]int(nil), idx...), Centroid: vec.Centroid(nil, sub)}
	g.Medoid = idx[vec.Medoid(sub)]
	g.Coherence = 1
	if len(idx) > 1 {
		var sum float64
		pairs := 0
		for a := 0; a < len(sub); a++ {
			for b := a + 1; b < len(sub); b++ {
				sum += cosine(sub[a], sub[b])
				pairs++
			}
		}
		g.Coherence = sum / float64(pairs)
	}
	return g
}

// cosine is the cosine similarity; zero vectors are similar to nothing.
func cosine(a, b []float32) float64 {
	na, nb := vec.Norm(a), vec.Norm(b)
	if na == 0 || nb == 0 {
		return 0
	}
	return float64(vec.Dot(a, b)) / (float64(na) * float64(nb))
}

// checkVectors requires at least one vector of a common, non-zero length.
func checkVectors(vs [][]float32) error {
	if len(vs) == 0 {
		return nil
	}
	dim := len(vs[0])
	if dim == 0 {
		return fmt.Errorf("%w: empty vector", ErrInvalid)
	}
	for i, v := range vs {
		if len(v) != dim {
			return fmt.Errorf("%w: vector %d has %d dimensions, want %d", ErrInvalid, i, len(v), dim)
		}
	}
	return nil
}
