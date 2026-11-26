package vec

import (
	"math"
	"math/rand/v2"
	"testing"
)

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func randVec(r *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = r.Float32()*2 - 1
	}
	return v
}

// ENC-070
func TestDotNormCosine(t *testing.T) {
	a := []float32{1, 2, 3}
	b := []float32{4, -5, 6}
	if got := Dot(a, b); got != 12 {
		t.Errorf("Dot = %v, want 12", got)
	}
	if got := Norm([]float32{3, 4}); got != 5 {
		t.Errorf("Norm = %v, want 5", got)
	}
	want := 12 / (math.Sqrt(14) * math.Sqrt(77))
	if got := Cosine(a, b); !near(float64(got), want, 1e-6) {
		t.Errorf("Cosine = %v, want %v", got, want)
	}
	if got := Cosine(a, a); !near(float64(got), 1, 1e-6) || got > 1 {
		t.Errorf("Cosine(a, a) = %v, want ≈ 1 and ≤ 1", got)
	}
	if got := Cosine(a, []float32{0, 0, 0}); got != 0 {
		t.Errorf("Cosine with zero vector = %v, want 0", got)
	}
	if got := Cosine(nil, nil); got != 0 {
		t.Errorf("Cosine(nil, nil) = %v, want 0", got)
	}
}

func TestCosineRange(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 1))
	for range 1000 {
		a := randVec(r, 1+r.IntN(64))
		b := randVec(r, len(a))
		if c := Cosine(a, b); c < -1 || c > 1 {
			t.Fatalf("Cosine = %v out of [-1, 1]", c)
		}
		neg := make([]float32, len(a))
		for i := range a {
			neg[i] = -a[i]
		}
		if c := Cosine(a, neg); c < -1 || c > -0.9999 {
			t.Fatalf("Cosine(a, -a) = %v, want ≈ -1", c)
		}
	}
}

func TestNormalize(t *testing.T) {
	v := []float32{3, 4}
	if n := Normalize(v); n != 5 {
		t.Errorf("Normalize returned %v, want 5", n)
	}
	if !near(float64(v[0]), 0.6, 1e-7) || !near(float64(v[1]), 0.8, 1e-7) {
		t.Errorf("Normalize = %v, want [0.6 0.8]", v)
	}
	z := []float32{0, 0}
	if n := Normalize(z); n != 0 || z[0] != 0 || z[1] != 0 {
		t.Errorf("Normalize(zero) = %v, %v", n, z)
	}

	src := []float32{0, 2}
	buf := make([]float32, 0, 8)
	got := Normalized(buf, src)
	if &got[0] != &buf[:1][0] {
		t.Error("Normalized did not reuse dst")
	}
	if got[1] != 1 || src[1] != 2 {
		t.Errorf("Normalized = %v, src = %v", got, src)
	}
	if got := Normalized(nil, src); len(got) != 2 || got[1] != 1 {
		t.Errorf("Normalized(nil) = %v", got)
	}
}

func TestDistance(t *testing.T) {
	a := []float32{1, 1, 1, 1, 1}
	b := []float32{1, 1, 1, 1, 4}
	if got := SquaredDistance(a, b); got != 9 {
		t.Errorf("SquaredDistance = %v, want 9", got)
	}
	if got := Distance(a, b); got != 3 {
		t.Errorf("Distance = %v, want 3", got)
	}
}

func TestMean(t *testing.T) {
	vs := [][]float32{{1, 2}, {3, 4}, {5, 9}}
	if got := Mean(nil, vs); got[0] != 3 || got[1] != 5 {
		t.Errorf("Mean = %v, want [3 5]", got)
	}
	if got := Mean(nil, nil); got != nil {
		t.Errorf("Mean(empty) = %v, want nil", got)
	}
	got := WeightedMean(nil, vs, []float32{1, 0, 1})
	if got[0] != 3 || got[1] != 5.5 {
		t.Errorf("WeightedMean = %v, want [3 5.5]", got)
	}
	if got := WeightedMean(nil, vs, []float32{0, 0, 0}); got != nil {
		t.Errorf("WeightedMean(zero weights) = %v, want nil", got)
	}
	dst := make([]float32, 2)
	if got := Mean(dst, vs); &got[0] != &dst[0] {
		t.Error("Mean did not reuse dst")
	}
}

func TestCentroidMedoid(t *testing.T) {
	vs := [][]float32{
		{1, 0},
		{0.9, 0.1},
		{0.8, 0.2},
		{0, 1},
	}
	c := Centroid(nil, vs)
	if !near(float64(Norm(c)), 1, 1e-6) {
		t.Errorf("Centroid not normalized: %v", c)
	}
	if got := Medoid(vs); got != 1 && got != 2 {
		t.Errorf("Medoid = %d, want 1 or 2", got)
	}
	if got := Medoid(nil); got != -1 {
		t.Errorf("Medoid(empty) = %d, want -1", got)
	}
	// Ties go to the lowest index.
	same := [][]float32{{1, 0}, {1, 0}, {1, 0}}
	if got := Medoid(same); got != 0 {
		t.Errorf("Medoid(identical) = %d, want 0", got)
	}
	if got := Centroid(nil, nil); got != nil {
		t.Errorf("Centroid(empty) = %v, want nil", got)
	}
	// Zero vectors must not produce NaN.
	if got := Medoid([][]float32{{0, 0}, {1, 0}}); got != 0 {
		t.Errorf("Medoid with zero vector = %d", got)
	}
}

func TestPanicsOnMismatch(t *testing.T) {
	cases := map[string]func(){
		"Dot":             func() { Dot([]float32{1}, []float32{1, 2}) },
		"SquaredDistance": func() { SquaredDistance([]float32{1}, []float32{1, 2}) },
		"WeightedMean":    func() { WeightedMean(nil, [][]float32{{1}, {1, 2}}, nil) },
		"weights":         func() { WeightedMean(nil, [][]float32{{1}}, []float32{1, 2}) },
	}
	for name, f := range cases {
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

// ENC-071
func TestConvert(t *testing.T) {
	v := []float32{1.5, -2.25, 0}
	f64 := ToFloat64(nil, v)
	if len(f64) != 3 || f64[0] != 1.5 || f64[1] != -2.25 {
		t.Errorf("ToFloat64 = %v", f64)
	}
	back := ToFloat32(nil, f64)
	for i := range v {
		if back[i] != v[i] {
			t.Errorf("round trip: %v != %v", back, v)
		}
	}
}

// ENC-071: no allocation when a target buffer is passed.
func TestConvertNoAlloc(t *testing.T) {
	v := make([]float32, 384)
	d64 := make([]float64, 384)
	d32 := make([]float32, 384)
	allocs := testing.AllocsPerRun(100, func() {
		d64 = ToFloat64(d64, v)
		d32 = ToFloat32(d32, d64)
	})
	if allocs != 0 {
		t.Errorf("allocs = %v, want 0", allocs)
	}
}

// ENC-072
func TestQuantizeInt8(t *testing.T) {
	r := rand.New(rand.NewPCG(2, 2))
	for range 100 {
		v := randVec(r, 384)
		q := QuantizeInt8(Int8{}, v)
		back := q.Dequantize(nil)
		var maxAbs float32
		for _, x := range v {
			maxAbs = max(maxAbs, float32(math.Abs(float64(x))))
		}
		for i := range v {
			if d := math.Abs(float64(back[i] - v[i])); d > float64(q.Scale)/2+1e-6 {
				t.Fatalf("component %d: error %v > scale/2 = %v", i, d, q.Scale/2)
			}
		}
		Normalize(v)
		w := randVec(r, 384)
		Normalize(w)
		qv, qw := QuantizeInt8(Int8{}, v), QuantizeInt8(Int8{}, w)
		if d := math.Abs(float64(DotInt8(qv, qw) - Dot(v, w))); d > 0.01 {
			t.Fatalf("DotInt8 error %v too large", d)
		}
	}

	z := QuantizeInt8(Int8{Values: []int8{5, 5, 5}}, []float32{0, 0})
	if z.Scale != 0 || len(z.Values) != 2 || z.Values[0] != 0 {
		t.Errorf("zero vector: %+v", z)
	}
	ext := QuantizeInt8(Int8{}, []float32{-2, 1, 2})
	if ext.Values[0] != -127 || ext.Values[2] != 127 {
		t.Errorf("extremes: %+v", ext)
	}
}

func BenchmarkCosine384(b *testing.B) {
	r := rand.New(rand.NewPCG(3, 3))
	x, y := randVec(r, 384), randVec(r, 384)
	var sink float32
	for b.Loop() {
		sink += Cosine(x, y)
	}
	_ = sink
}

func BenchmarkDotInt8_384(b *testing.B) {
	r := rand.New(rand.NewPCG(4, 4))
	x := QuantizeInt8(Int8{}, randVec(r, 384))
	y := QuantizeInt8(Int8{}, randVec(r, 384))
	var sink float32
	for b.Loop() {
		sink += DotInt8(x, y)
	}
	_ = sink
}
