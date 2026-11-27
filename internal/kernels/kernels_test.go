package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func randVec(r *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = r.Float32()*2 - 1
	}
	return v
}

func TestDot(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, n := range []int{0, 1, 3, 4, 5, 7, 8, 384, 1023} {
		a, b := randVec(r, n), randVec(r, n)
		var want float64
		for i := range a {
			want += float64(a[i]) * float64(b[i])
		}
		got := Dot(a, b)
		if math.Abs(float64(got)-want) > 1e-4*math.Max(1, math.Abs(want)) {
			t.Errorf("n=%d: Dot = %v, want %v", n, got, want)
		}
	}
}

func TestDotInt8(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for _, n := range []int{0, 1, 5, 384} {
		a, b := make([]int8, n), make([]int8, n)
		var want int32
		for i := range a {
			a[i] = int8(r.IntN(256) - 128)
			b[i] = int8(r.IntN(256) - 128)
			want += int32(a[i]) * int32(b[i])
		}
		if got := DotInt8(a, b); got != want {
			t.Errorf("n=%d: DotInt8 = %d, want %d", n, got, want)
		}
	}
	// Extremes must not overflow int32 for realistic lengths.
	a := make([]int8, 4096)
	for i := range a {
		a[i] = -128
	}
	if got, want := DotInt8(a, a), int32(4096*128*128); got != want {
		t.Errorf("extreme: got %d, want %d", got, want)
	}
}

func TestDotPanicsOnMismatch(t *testing.T) {
	for name, f := range map[string]func(){
		"Dot":     func() { Dot(make([]float32, 2), make([]float32, 3)) },
		"DotInt8": func() { DotInt8(make([]int8, 2), make([]int8, 3)) },
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Error("no panic")
				}
			}()
			f()
		})
	}
}

// TestMatMulTransB checks the tiled kernel against the naive triple loop for
// shapes that hit full tiles and every kind of edge.
func TestMatMulTransB(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	shapes := [][3]int{
		{0, 3, 4}, {3, 0, 4}, {1, 1, 1}, {4, 4, 4}, {5, 7, 3}, {8, 8, 0},
		{16, 384, 384}, {13, 1536, 384}, {64, 130, 96}, {7, 65, 33},
	}
	for _, s := range shapes {
		m, n, k := s[0], s[1], s[2]
		a, b := randVec(r, m*k), randVec(r, n*k)
		want := make([]float32, m*n)
		MatMulTransBNaive(want, a, b, m, n, k)
		for _, workers := range []int{1, 2, 3, 8} {
			got := make([]float32, m*n)
			MatMulTransB(got, a, b, m, n, k, workers)
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("m=%d n=%d k=%d workers=%d: c[%d] = %v, want %v (must be bit-identical)",
						m, n, k, workers, i, got[i], want[i])
				}
			}
		}
	}
}

func TestMatMulTransBPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("no panic for short buffer")
		}
	}()
	MatMulTransB(make([]float32, 3), make([]float32, 4), make([]float32, 4), 2, 2, 2, 1)
}

// Shapes of one 384-dimensional MiniLM-L12 layer (e5-small, ADR-003) for
// 16 and 64 tokens: attention projections (384→384) and the feed-forward
// layers (384→1536, 1536→384).
var benchShapes = []struct {
	name    string
	m, n, k int
}{
	{"tok16/proj384", 16, 384, 384},
	{"tok16/ffn_up", 16, 1536, 384},
	{"tok16/ffn_down", 16, 384, 1536},
	{"tok64/proj384", 64, 384, 384},
	{"tok64/ffn_up", 64, 1536, 384},
	{"tok64/ffn_down", 64, 384, 1536},
}

func benchMatMul(b *testing.B, f func(c, x, w []float32, m, n, k int)) {
	r := rand.New(rand.NewPCG(7, 8))
	for _, s := range benchShapes {
		b.Run(s.name, func(b *testing.B) {
			x, w := randVec(r, s.m*s.k), randVec(r, s.n*s.k)
			c := make([]float32, s.m*s.n)
			flops := 2 * float64(s.m) * float64(s.n) * float64(s.k)
			b.ResetTimer()
			for b.Loop() {
				f(c, x, w, s.m, s.n, s.k)
			}
			b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
		})
	}
}

func BenchmarkMatMulNaive(b *testing.B) {
	benchMatMul(b, MatMulTransBNaive)
}

func BenchmarkMatMulTiled1(b *testing.B) {
	benchMatMul(b, func(c, x, w []float32, m, n, k int) { MatMulTransB(c, x, w, m, n, k, 1) })
}

func BenchmarkMatMulTiledAll(b *testing.B) {
	benchMatMul(b, func(c, x, w []float32, m, n, k int) { MatMulTransB(c, x, w, m, n, k, 0) })
}

func BenchmarkDot(b *testing.B) {
	r := rand.New(rand.NewPCG(9, 10))
	for _, n := range []int{384, 1024} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			x, y := randVec(r, n), randVec(r, n)
			var sink float32
			for b.Loop() {
				sink += Dot(x, y)
			}
			_ = sink
		})
	}
}

func BenchmarkDotInt8(b *testing.B) {
	x, y := make([]int8, 384), make([]int8, 384)
	var sink int32
	for b.Loop() {
		sink += DotInt8(x, y)
	}
	_ = sink
}

func randInt8(r *rand.Rand, n int) []int8 {
	v := make([]int8, n)
	for i := range v {
		v[i] = int8(r.IntN(255) - 127)
	}
	return v
}

func TestParallelRows(t *testing.T) {
	seen := make([]int32, 1000)
	ParallelRows(len(seen), 8, func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			seen[i]++
		}
	})
	for i, v := range seen {
		if v != 1 {
			t.Fatalf("row %d visited %d times", i, v)
		}
	}
}

func TestMatMulF32I8TransB(t *testing.T) {
	r := rand.New(rand.NewPCG(15, 16))
	for _, s := range [][3]int{{0, 3, 4}, {1, 1, 1}, {5, 7, 3}, {13, 1536, 384}, {64, 130, 96}, {7, 65, 33}, {70, 200, 64}} {
		m, n, k := s[0], s[1], s[2]
		a, b, sc := randVec(r, m*k), randInt8(r, n*k), randVec(r, n)
		want := make([]float32, m*n)
		MatMulF32I8Naive(want, a, b, sc, m, n, k)
		for _, w := range []int{1, 3, 8} {
			got := make([]float32, m*n)
			MatMulF32I8TransB(got, a, b, sc, m, n, k, w)
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("m=%d n=%d k=%d workers=%d: c[%d] = %v, want %v (bit-identical)", m, n, k, w, i, got[i], want[i])
				}
			}
		}
	}
	defer func() {
		if recover() == nil {
			t.Error("no panic for short scale")
		}
	}()
	MatMulF32I8TransB(make([]float32, 4), make([]float32, 4), make([]int8, 4), nil, 2, 2, 2, 1)
}

func BenchmarkMatMulF32I8(b *testing.B) {
	r := rand.New(rand.NewPCG(17, 18))
	for _, s := range benchShapes {
		for _, w := range []int{1, 0} {
			name := s.name + "/1core"
			if w == 0 {
				name = s.name + "/all"
			}
			b.Run(name, func(b *testing.B) {
				x, y, sc := randVec(r, s.m*s.k), randInt8(r, s.n*s.k), randVec(r, s.n)
				c := make([]float32, s.m*s.n)
				flops := 2 * float64(s.m) * float64(s.n) * float64(s.k)
				for b.Loop() {
					MatMulF32I8TransB(c, x, y, sc, s.m, s.n, s.k, w)
				}
				b.ReportMetric(flops*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOP/s")
			})
		}
	}
}
