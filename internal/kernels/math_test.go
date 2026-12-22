package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestSIMDActive(t *testing.T) { t.Logf("SIMD = %v", SIMD) }

func TestExpNeg(t *testing.T) {
	worst := 0.0
	for x := float32(0); x > expMin; x -= 0.0013 {
		want := math.Exp(float64(x))
		worst = max(worst, math.Abs(float64(expNeg(x))-want)/want)
	}
	if worst > 2e-7 {
		t.Errorf("relative error %.2g", worst)
	}
	if expNeg(0) != 1 || expNeg(-1000) != 0 || expNeg(float32(math.Inf(-1))) != 0 {
		t.Error("wrong limits")
	}
}

func TestSoftmax(t *testing.T) {
	Softmax(nil, 1)
	r := rand.New(rand.NewPCG(7, 8))
	for _, n := range []int{1, 2, 3, 4, 7, 8, 9, 31, 512, 1023} {
		for _, spread := range []float32{0, 1, 30, 1e4} {
			x := randVec(r, n)
			for i := range x {
				x[i] = x[i]*spread - spread
			}
			const scale = 0.176776695
			m := math.Inf(-1)
			for _, v := range x {
				m = max(m, float64(v)*scale)
			}
			var sum float64
			want := make([]float64, n)
			for i, v := range x {
				want[i] = math.Exp(float64(v)*scale - m)
				sum += want[i]
			}
			plain := append([]float32(nil), x...)
			softmaxGo(plain, scale)
			Softmax(x, scale)
			// Rounding scale·x to float32 before the exponential limits the
			// accuracy for large scores, as in PyTorch.
			tol := 1e-6 + 2e-7*float64(spread)*scale
			for i := range x {
				if math.Abs(float64(x[i])-want[i]/sum) > tol {
					t.Fatalf("n=%d spread=%v: [%d] = %v, want %v", n, spread, i, x[i], want[i]/sum)
				}
				if SIMD && x[i] != plain[i] {
					t.Fatalf("n=%d spread=%v: [%d] = %v, pure Go %v (must be bit-identical)", n, spread, i, x[i], plain[i])
				}
			}
		}
	}
}

func TestGELU(t *testing.T) {
	for _, c := range []struct {
		name  string
		apply func([]float32)
		exact func(float64) float64
	}{{"erf", GELU, geluErfExact}, {"tanh", GELUTanh, geluTanhExact}} {
		worst := 0.0
		for x := float32(-9); x < 9; x += 0.00037 {
			v := []float32{x}
			c.apply(v)
			want := c.exact(float64(x))
			worst = max(worst, math.Abs(float64(v[0])-want)/max(1, math.Abs(want)))
		}
		if worst > 3e-7 {
			t.Errorf("%s: error %.2g", c.name, worst)
		}
		inf := float32(math.Inf(1))
		v := []float32{inf, -inf, float32(math.NaN()), 100, -100, geluRange, -geluRange, math.Nextafter32(geluRange, 0)}
		c.apply(v)
		if v[0] != inf || v[1] != 0 || v[2] == v[2] || v[3] != 100 || v[4] != 0 {
			t.Errorf("%s: special values %v", c.name, v)
		}
	}
}

// The kernels in use give the results of the pure Go kernels for all sizes
// around the tile and vector widths. On arm64 they are bit-identical
// (ADR-023), except Dot, which uses more accumulators.
func TestKernelsMatchPureGo(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	for _, m := range []int{1, 3, 4, 5, 8, 33} {
		for _, n := range []int{1, 4, 15, 16, 17, 35, 64, 100} {
			for _, k := range []int{0, 1, 3, 4, 15, 16, 17, 32, 65} {
				a, b := randVec(r, m*k), randVec(r, n*k)
				got, want := make([]float32, m*n), make([]float32, m*n)
				MatMulTransBSerial(got, a, b, m, n, k)
				matMulTransBBlock(want, a, b, n, k, 0, m, 0, n)
				q, scale := make([]int8, n*k), randVec(r, n)
				for i := range q {
					q[i] = int8(r.IntN(256) - 128)
				}
				gotQ, wantQ := make([]float32, m*n), make([]float32, m*n)
				f32i8MulBlock(gotQ, a, q, scale, n, k, 0, m, 0, n)
				f32i8Block(wantQ, a, q, scale, n, k, 0, m, 0, n)
				for i := range got {
					if got[i] != want[i] || gotQ[i] != wantQ[i] {
						t.Fatalf("m=%d n=%d k=%d [%d]: float32 %v, %v; int8 %v, %v", m, n, k, i, got[i], want[i], gotQ[i], wantQ[i])
					}
				}
			}
		}
	}
	for n := range 100 {
		a, b := randVec(r, n), randVec(r, n)
		if got, want := Dot(a, b), dotGo(a, b); math.Abs(float64(got-want)) > 1e-5 {
			t.Errorf("Dot n=%d: %v, want %v", n, got, want)
		}
		x, y := make([]int8, n), make([]int8, n)
		for i := range x {
			x[i], y[i] = int8(r.IntN(256)-128), int8(r.IntN(256)-128)
		}
		if got, want := DotInt8(x, y), dotInt8Go(x, y); got != want {
			t.Errorf("DotInt8 n=%d: %d, want %d", n, got, want)
		}
	}
}

func TestMatMulTransBSerialPanics(t *testing.T) {
	MatMulTransBSerial(nil, nil, nil, 0, 3, 4) // empty is fine
	defer func() {
		if recover() == nil {
			t.Error("no panic for short buffer")
		}
	}()
	MatMulTransBSerial(make([]float32, 3), make([]float32, 4), make([]float32, 4), 2, 2, 2)
}

func BenchmarkSoftmax(b *testing.B) {
	src := randVec(rand.New(rand.NewPCG(1, 1)), 128)
	x := make([]float32, len(src))
	for b.Loop() {
		copy(x, src)
		Softmax(x, 0.2)
	}
}

func BenchmarkGELU(b *testing.B) {
	src := randVec(rand.New(rand.NewPCG(1, 1)), 1536)
	x := make([]float32, len(src))
	for b.Loop() {
		copy(x, src)
		GELU(x)
	}
}
