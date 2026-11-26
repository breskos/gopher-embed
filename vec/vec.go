// Package vec provides helpers for []float32 embedding vectors: dot product,
// cosine similarity, norms, means, centroid and medoid, conversion to
// []float64 for gopher-learn, and per-vector int8 quantization
// (ENC-070 – ENC-072).
//
// Functions that combine two vectors panic if their lengths differ. That is a
// programming error (vectors of different models or dimensions mixed), not a
// data error; the index and encoder packages check dimensions and return
// errors before calling into vec.
//
// All functions are deterministic: the same input gives bit-identical output
// on the same CPU architecture (LP-4).
package vec

import (
	"math"

	"github.com/breskos/gopher-embed/internal/kernels"
)

// Dot returns the dot product of a and b.
func Dot(a, b []float32) float32 {
	return kernels.Dot(a, b)
}

// Norm returns the Euclidean (L2) norm of v.
func Norm(v []float32) float32 {
	return float32(math.Sqrt(float64(kernels.Dot(v, v))))
}

// Normalize scales v in place to unit length and returns its previous norm.
// A zero vector is left unchanged and 0 is returned.
func Normalize(v []float32) float32 {
	n := Norm(v)
	if n == 0 {
		return 0
	}
	inv := 1 / n
	for i := range v {
		v[i] *= inv
	}
	return n
}

// Normalized returns a unit-length copy of v. The result is written to dst
// if it has enough capacity, otherwise a new slice is allocated.
func Normalized(dst, v []float32) []float32 {
	dst = resize(dst, len(v))
	copy(dst, v)
	Normalize(dst)
	return dst
}

// Cosine returns the cosine similarity of a and b in [-1, 1]. It returns 0 if
// either vector is zero. For vectors that are already normalized, Dot gives
// the same value and is cheaper.
func Cosine(a, b []float32) float32 {
	na, nb := Norm(a), Norm(b)
	if na == 0 || nb == 0 {
		return 0
	}
	c := kernels.Dot(a, b) / (na * nb)
	// Rounding can push the value slightly outside [-1, 1].
	return max(-1, min(1, c))
}

// SquaredDistance returns the squared Euclidean distance between a and b.
func SquaredDistance(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("vec: SquaredDistance: length mismatch")
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		d0, d1, d2, d3 := a[i]-b[i], a[i+1]-b[i+1], a[i+2]-b[i+2], a[i+3]-b[i+3]
		s0 += d0 * d0
		s1 += d1 * d1
		s2 += d2 * d2
		s3 += d3 * d3
	}
	for ; i < len(a); i++ {
		d := a[i] - b[i]
		s0 += d * d
	}
	return (s0 + s1) + (s2 + s3)
}

// Distance returns the Euclidean distance between a and b.
func Distance(a, b []float32) float32 {
	return float32(math.Sqrt(float64(SquaredDistance(a, b))))
}

// Mean writes the component-wise mean of vs to dst and returns it. dst is
// reused if it has enough capacity. Mean returns nil if vs is empty. All
// vectors must have the same length.
//
// Sums are accumulated in float64 so the result does not depend on how many
// vectors are averaged.
func Mean(dst []float32, vs [][]float32) []float32 {
	if len(vs) == 0 {
		return nil
	}
	return WeightedMean(dst, vs, nil)
}

// WeightedMean writes the weighted component-wise mean of vs to dst and
// returns it. weights must be nil (all weights 1) or have one entry per
// vector. It returns nil if vs is empty or the weights sum to zero.
func WeightedMean(dst []float32, vs [][]float32, weights []float32) []float32 {
	if len(vs) == 0 {
		return nil
	}
	if weights != nil && len(weights) != len(vs) {
		panic("vec: WeightedMean: len(weights) != len(vs)")
	}
	dim := len(vs[0])
	acc := make([]float64, dim)
	var total float64
	for i, v := range vs {
		if len(v) != dim {
			panic("vec: WeightedMean: vectors of different length")
		}
		w := 1.0
		if weights != nil {
			w = float64(weights[i])
		}
		total += w
		for j, x := range v {
			acc[j] += w * float64(x)
		}
	}
	if total == 0 {
		return nil
	}
	dst = resize(dst, dim)
	for j := range dst {
		dst[j] = float32(acc[j] / total)
	}
	return dst
}

// Centroid returns the normalized mean of vs: the direction that is, on
// average, most similar to all vectors under cosine similarity. It returns
// nil if vs is empty.
func Centroid(dst []float32, vs [][]float32) []float32 {
	dst = Mean(dst, vs)
	if dst != nil {
		Normalize(dst)
	}
	return dst
}

// Medoid returns the index of the vector with the highest summed cosine
// similarity to all other vectors: the most representative member of a
// group. Ties go to the lowest index. It returns -1 if vs is empty.
//
// The cost is O(n²·dim); for large groups compute the centroid instead and
// pick the most similar member.
func Medoid(vs [][]float32) int {
	if len(vs) == 0 {
		return -1
	}
	norms := make([]float32, len(vs))
	for i, v := range vs {
		norms[i] = Norm(v)
	}
	sums := make([]float64, len(vs))
	for i := range vs {
		for j := i + 1; j < len(vs); j++ {
			var c float64
			if norms[i] != 0 && norms[j] != 0 {
				c = float64(kernels.Dot(vs[i], vs[j]) / (norms[i] * norms[j]))
			}
			sums[i] += c
			sums[j] += c
		}
	}
	best := 0
	for i := 1; i < len(sums); i++ {
		if sums[i] > sums[best] {
			best = i
		}
	}
	return best
}

func resize(dst []float32, n int) []float32 {
	if cap(dst) >= n {
		return dst[:n]
	}
	return make([]float32, n)
}
