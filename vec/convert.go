package vec

import (
	"math"

	"github.com/breskos/gopher-embed/internal/kernels"
)

// ToFloat64 converts v to float64, for example as input for gopher-learn
// (ENC-071, API-030). The result is written to dst if it has enough
// capacity, so repeated conversions do not allocate.
func ToFloat64(dst []float64, v []float32) []float64 {
	if cap(dst) >= len(v) {
		dst = dst[:len(v)]
	} else {
		dst = make([]float64, len(v))
	}
	for i, x := range v {
		dst[i] = float64(x)
	}
	return dst
}

// ToFloat32 converts v to float32, rounding to the nearest representable
// value. The result is written to dst if it has enough capacity.
func ToFloat32(dst []float32, v []float64) []float32 {
	dst = resize(dst, len(v))
	for i, x := range v {
		dst[i] = float32(x)
	}
	return dst
}

// Int8 is a vector quantized to int8 with one scale per vector (ENC-072):
// component i is approximately Scale * float32(Values[i]).
type Int8 struct {
	Values []int8
	Scale  float32
}

// QuantizeInt8 quantizes v symmetrically: the component with the largest
// absolute value maps to ±127. dst.Values is reused if it has enough
// capacity. A zero vector gets scale 0. NaN components are not allowed;
// loaders reject them before vectors reach this function (ENC-011).
func QuantizeInt8(dst Int8, v []float32) Int8 {
	if cap(dst.Values) >= len(v) {
		dst.Values = dst.Values[:len(v)]
	} else {
		dst.Values = make([]int8, len(v))
	}
	var maxAbs float32
	for _, x := range v {
		maxAbs = max(maxAbs, float32(math.Abs(float64(x))))
	}
	if maxAbs == 0 {
		clear(dst.Values)
		dst.Scale = 0
		return dst
	}
	dst.Scale = maxAbs / 127
	inv := 127 / maxAbs
	for i, x := range v {
		q := math.Round(float64(x * inv))
		dst.Values[i] = int8(max(-127, min(127, q)))
	}
	return dst
}

// Dequantize writes the float32 approximation of q to dst and returns it.
func (q Int8) Dequantize(dst []float32) []float32 {
	dst = resize(dst, len(q.Values))
	for i, x := range q.Values {
		dst[i] = q.Scale * float32(x)
	}
	return dst
}

// DotInt8 returns the approximate dot product of two quantized vectors.
// The integer products are accumulated exactly in int32.
func DotInt8(a, b Int8) float32 {
	return float32(kernels.DotInt8(a.Values, b.Values)) * a.Scale * b.Scale
}
