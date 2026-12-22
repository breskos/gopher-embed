//go:build !(goexperiment.simd && arm64 && go1.27)

package kernels

// SIMD reports whether the kernels use vector instructions (ADR-023).
const SIMD = false

func dot(a, b []float32) float32         { return dotGo(a, b) }
func dotInt8(a, b []int8) int32          { return dotInt8Go(a, b) }
func softmax(x []float32, scale float32) { softmaxGo(x, scale) }

func matMulBlock(c, a, b []float32, n, k, i0, i1, j0, j1 int) {
	matMulTransBBlock(c, a, b, n, k, i0, i1, j0, j1)
}

func f32i8MulBlock(c, a []float32, b []int8, scale []float32, n, k, i0, i1, j0, j1 int) {
	f32i8Block(c, a, b, scale, n, k, i0, i1, j0, j1)
}
