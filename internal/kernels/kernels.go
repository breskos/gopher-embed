// Package kernels holds the numeric hot paths shared by the public packages:
// dot products and matrix multiplication in pure Go (ENC-025).
//
// Determinism (LP-4, ENC-024, docs/adr/002-determinism.md): every output
// element is computed by exactly one goroutine with a fixed summation order.
// Results therefore do not depend on the number of workers. They may differ
// between CPU architectures because the Go compiler is allowed to fuse
// multiply-add on some of them (for example arm64).
package kernels

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Dot returns the dot product of a and b. It panics if the lengths differ.
//
// Independent accumulators hide the latency of the floating-point adds; they
// are combined in a fixed order. The pure Go variant uses four, the SIMD
// variant 16, so the two differ in the last bits (ADR-023).
func Dot(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("kernels: Dot: length mismatch")
	}
	return dot(a, b)
}

// dotGo uses four accumulators. More of them do not fit the registers the
// compiler uses for this loop and make it slower.
func dotGo(a, b []float32) float32 {
	b = b[:len(a)] // removes bounds checks
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		aa := a[i : i+4 : i+4]
		bb := b[i : i+4 : i+4]
		s0 += aa[0] * bb[0]
		s1 += aa[1] * bb[1]
		s2 += aa[2] * bb[2]
		s3 += aa[3] * bb[3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// DotInt8 returns the dot product of two int8 vectors, accumulated in int32.
// It panics if the lengths differ.
func DotInt8(a, b []int8) int32 {
	if len(a) != len(b) {
		panic("kernels: DotInt8: length mismatch")
	}
	return dotInt8(a, b)
}

func dotInt8Go(a, b []int8) int32 {
	b = b[:len(a)] // removes bounds checks
	var s0, s1, s2, s3 int32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		aa := a[i : i+4 : i+4]
		bb := b[i : i+4 : i+4]
		s0 += int32(aa[0]) * int32(bb[0])
		s1 += int32(aa[1]) * int32(bb[1])
		s2 += int32(aa[2]) * int32(bb[2])
		s3 += int32(aa[3]) * int32(bb[3])
	}
	for ; i < len(a); i++ {
		s0 += int32(a[i]) * int32(b[i])
	}
	return s0 + s1 + s2 + s3
}

// MatMulTransB computes c = a · bᵀ, where a is m×k, b is n×k and c is m×n,
// all row-major. This is the layout of a linear layer with PyTorch weights
// ([out, in]): every output element is a dot product of two contiguous rows.
//
// workers is the number of goroutines; values < 1 mean runtime.GOMAXPROCS(0).
// The result is bit-identical for every worker count.
func MatMulTransB(c, a, b []float32, m, n, k, workers int) {
	if m < 0 || n < 0 || k < 0 {
		panic("kernels: MatMulTransB: negative dimension")
	}
	if len(a) < m*k || len(b) < n*k || len(c) < m*n {
		panic("kernels: MatMulTransB: buffer too small")
	}
	if m == 0 || n == 0 {
		return
	}
	if m*n*k < 1<<15 {
		workers = 1
	}
	parallelBlocks(m, n, workers, func(i0, i1, j0, j1 int) {
		matMulBlock(c, a, b, n, k, i0, i1, j0, j1)
	})
}

// MatMulTransBSerial is MatMulTransB on the calling goroutine. It allocates
// nothing, for callers that split the work themselves.
func MatMulTransBSerial(c, a, b []float32, m, n, k int) {
	if m <= 0 || n <= 0 || k < 0 {
		return
	}
	if len(a) < m*k || len(b) < n*k || len(c) < m*n {
		panic("kernels: MatMulTransBSerial: buffer too small")
	}
	matMulBlock(c, a, b, n, k, 0, m, 0, n)
}

// Block sizes of the parallel partition. Every output element belongs to
// exactly one block, so results do not depend on the partition or on the
// number of workers.
const (
	rowBlock = 32
	colBlock = 64
)

// ParallelRows runs f on row ranges [i0, i1) of m rows with up to workers
// goroutines (< 1: GOMAXPROCS). Each row belongs to one range, so
// row-wise work stays deterministic.
func ParallelRows(m, workers int, f func(i0, i1 int)) {
	parallelBlocks(m, 1, workers, func(i0, i1, _, _ int) { f(i0, i1) })
}

// parallelBlocks splits an m×n output into row and column blocks and runs
// f on them with up to workers goroutines (< 1: GOMAXPROCS).
func parallelBlocks(m, n, workers int, f func(i0, i1, j0, j1 int)) {
	if workers < 1 {
		workers = runtime.GOMAXPROCS(0)
	}
	// Few rows (a single short text) give few blocks; narrower column
	// blocks keep all cores busy.
	cbw := colBlock
	if m <= rowBlock {
		cbw = colBlock / 4
	}
	rb := (m + rowBlock - 1) / rowBlock
	cb := (n + cbw - 1) / cbw
	total := rb * cb
	if workers == 1 || total == 1 {
		f(0, m, 0, n)
		return
	}
	workers = min(workers, total)
	var next atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				t := int(next.Add(1)) - 1
				if t >= total {
					return
				}
				i0 := (t / cb) * rowBlock
				j0 := (t % cb) * cbw
				f(i0, min(i0+rowBlock, m), j0, min(j0+cbw, n))
			}
		}()
	}
	wg.Wait()
}

// matMulTransBBlock computes the rows [i0, i1) and columns [j0, j1) of c.
// It uses a 4×4 register tile: four rows of a and four rows of b are
// combined into 16 accumulators, so each loaded value is reused four times.
func matMulTransBBlock(c, a, b []float32, n, k, i0, i1, j0, j1 int) {
	i := i0
	for ; i+4 <= i1; i += 4 {
		a0 := a[(i+0)*k : (i+1)*k : (i+1)*k]
		a1 := a[(i+1)*k : (i+2)*k : (i+2)*k]
		a2 := a[(i+2)*k : (i+3)*k : (i+3)*k]
		a3 := a[(i+3)*k : (i+4)*k : (i+4)*k]
		j := j0
		for ; j+4 <= j1; j += 4 {
			b0 := b[(j+0)*k : (j+1)*k : (j+1)*k]
			b1 := b[(j+1)*k : (j+2)*k : (j+2)*k]
			b2 := b[(j+2)*k : (j+3)*k : (j+3)*k]
			b3 := b[(j+3)*k : (j+4)*k : (j+4)*k]
			var c00, c01, c02, c03 float32
			var c10, c11, c12, c13 float32
			var c20, c21, c22, c23 float32
			var c30, c31, c32, c33 float32
			for p := range k {
				x0, x1, x2, x3 := a0[p], a1[p], a2[p], a3[p]
				y0, y1, y2, y3 := b0[p], b1[p], b2[p], b3[p]
				c00 += x0 * y0
				c01 += x0 * y1
				c02 += x0 * y2
				c03 += x0 * y3
				c10 += x1 * y0
				c11 += x1 * y1
				c12 += x1 * y2
				c13 += x1 * y3
				c20 += x2 * y0
				c21 += x2 * y1
				c22 += x2 * y2
				c23 += x2 * y3
				c30 += x3 * y0
				c31 += x3 * y1
				c32 += x3 * y2
				c33 += x3 * y3
			}
			r0 := c[(i+0)*n+j : (i+0)*n+j+4 : (i+0)*n+j+4]
			r1 := c[(i+1)*n+j : (i+1)*n+j+4 : (i+1)*n+j+4]
			r2 := c[(i+2)*n+j : (i+2)*n+j+4 : (i+2)*n+j+4]
			r3 := c[(i+3)*n+j : (i+3)*n+j+4 : (i+3)*n+j+4]
			r0[0], r0[1], r0[2], r0[3] = c00, c01, c02, c03
			r1[0], r1[1], r1[2], r1[3] = c10, c11, c12, c13
			r2[0], r2[1], r2[2], r2[3] = c20, c21, c22, c23
			r3[0], r3[1], r3[2], r3[3] = c30, c31, c32, c33
		}
		// Remaining columns: 4×1 tiles (four rows of a, one row of b).
		for ; j < j1; j++ {
			bj := b[j*k : (j+1)*k : (j+1)*k]
			var s0, s1, s2, s3 float32
			for p := range k {
				y := bj[p]
				s0 += a0[p] * y
				s1 += a1[p] * y
				s2 += a2[p] * y
				s3 += a3[p] * y
			}
			c[(i+0)*n+j] = s0
			c[(i+1)*n+j] = s1
			c[(i+2)*n+j] = s2
			c[(i+3)*n+j] = s3
		}
	}
	// Remaining rows: 1×4 tiles (one row of a, four rows of b), then single
	// elements. Every element is still one accumulator summed over p in
	// order, so its value does not depend on which tile computed it.
	for ; i < i1; i++ {
		ai := a[i*k : (i+1)*k : (i+1)*k]
		j := j0
		for ; j+4 <= j1; j += 4 {
			b0 := b[(j+0)*k : (j+1)*k : (j+1)*k]
			b1 := b[(j+1)*k : (j+2)*k : (j+2)*k]
			b2 := b[(j+2)*k : (j+3)*k : (j+3)*k]
			b3 := b[(j+3)*k : (j+4)*k : (j+4)*k]
			var s0, s1, s2, s3 float32
			for p := range k {
				x := ai[p]
				s0 += x * b0[p]
				s1 += x * b1[p]
				s2 += x * b2[p]
				s3 += x * b3[p]
			}
			r := c[i*n+j : i*n+j+4 : i*n+j+4]
			r[0], r[1], r[2], r[3] = s0, s1, s2, s3
		}
		for ; j < j1; j++ {
			c[i*n+j] = dotSeq(ai, b[j*k:(j+1)*k])
		}
	}
}

// dotSeq is a single-accumulator dot product. It uses the same summation
// order as the 4×4 tile, so an element's value does not depend on whether it
// was computed in a full tile or in an edge row/column.
func dotSeq(a, b []float32) float32 {
	b = b[:len(a)]
	var s float32
	for p := range a {
		s += a[p] * b[p]
	}
	return s
}

// MatMulTransBNaive is the straightforward triple loop. It is the reference
// for tests and the baseline for benchmarks.
func MatMulTransBNaive(c, a, b []float32, m, n, k int) {
	for i := range m {
		for j := range n {
			var s float32
			for p := range k {
				s += a[i*k+p] * b[j*k+p]
			}
			c[i*n+j] = s
		}
	}
}
