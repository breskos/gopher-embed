package kernels

import "math"

// Constants of the float32 exponential (Cephes expf): the argument is
// reduced to n·ln2 + r with |r| ≤ ln2/2, ln2 split into two parts.
const (
	expMin  = -87.3 // below, e^x is not a normal float32 and counts as 0
	expLog2 = 1.44269504088896341
	expC1   = 0.693359375
	expC2   = -2.12194440e-4
	expP0   = 1.9875691500e-4
	expP1   = 1.3981999507e-3
	expP2   = 8.3334519073e-3
	expP3   = 4.1665795894e-2
	expP4   = 1.6666665459e-1
	expP5   = 5.0000001201e-1
)

// expNeg returns e^x for x ≤ 0 with a relative error of about 1e-7, which
// is the precision of float32. Values below expMin give 0.
func expNeg(x float32) float32 {
	if x < expMin {
		return 0
	}
	n := int32(x*expLog2 - 0.5) // rounds to nearest, because x ≤ 0
	f := float32(n)
	r := x - f*expC1
	r = r - f*expC2
	z := r * r
	y := float32(expP0)
	y = y*r + expP1
	y = y*r + expP2
	y = y*r + expP3
	y = y*r + expP4
	y = y*r + expP5
	y = y*z + r
	y = y + 1
	return y * math.Float32frombits(uint32(n+127)<<23)
}

// Softmax replaces x by softmax(scale · x), computed in float32. The sum
// uses four accumulators in a fixed order.
func Softmax(x []float32, scale float32) {
	if len(x) == 0 {
		return
	}
	softmax(x, scale)
}

func softmaxGo(x []float32, scale float32) {
	m := x[0]
	for _, v := range x[1:] {
		m = max(m, v)
	}
	m = float32(m * scale) // the conversion keeps the compiler from fusing it below
	var s [4]float32
	for i, v := range x {
		e := expNeg(min(v*scale-m, 0))
		x[i] = e
		s[i&3] += e
	}
	inv := 1 / ((s[0] + s[1]) + (s[2] + s[3]))
	for i := range x {
		x[i] *= inv
	}
}

// The GELU functions are read from tables of cubic Hermite segments over
// [-geluRange, geluRange]. The interpolation error is below 1e-9, far under
// the rounding of float32. Outside the range GELU is 0 or x within 1e-8.
const (
	geluRange = 6
	geluSteps = 64 // segments per unit
)

type cubicTable [2 * geluRange * geluSteps][4]float32

var (
	geluErf  = newCubicTable(geluErfExact, geluErfSlope)
	geluTanh = newCubicTable(geluTanhExact, geluTanhSlope)
)

func geluErfExact(x float64) float64 { return 0.5 * x * (1 + math.Erf(x/math.Sqrt2)) }

func geluErfSlope(x float64) float64 {
	return 0.5*(1+math.Erf(x/math.Sqrt2)) + x*math.Exp(-x*x/2)/math.Sqrt(2*math.Pi)
}

func geluTanhExact(x float64) float64 {
	return 0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
}

func geluTanhSlope(x float64) float64 {
	c := math.Sqrt(2 / math.Pi)
	t := math.Tanh(c * (x + 0.044715*x*x*x))
	return 0.5*(1+t) + 0.5*x*(1-t*t)*c*(1+3*0.044715*x*x)
}

func newCubicTable(f, slope func(float64) float64) *cubicTable {
	t := new(cubicTable)
	const h = 1.0 / geluSteps
	for i := range t {
		x0 := float64(i)*h - geluRange
		y0, y1 := f(x0), f(x0+h)
		d0, d1 := slope(x0)*h, slope(x0+h)*h
		t[i] = [4]float32{
			float32(y0), float32(d0),
			float32(3*(y1-y0) - 2*d0 - d1), float32(2*(y0-y1) + d0 + d1),
		}
	}
	return t
}

// GELU applies the exact (erf) GELU to every element of x.
func GELU(x []float32) { geluErf.apply(x) }

// GELUTanh applies the tanh approximation of GELU to every element of x.
func GELUTanh(x []float32) { geluTanh.apply(x) }

func (t *cubicTable) apply(x []float32) {
	for i, v := range x {
		if v >= geluRange { // stays v
			continue
		}
		if v < -geluRange {
			x[i] = 0
			continue
		}
		k := int((v + geluRange) * geluSteps) // NaN gives an arbitrary index
		if uint(k) >= uint(len(t)) {
			if v != v {
				continue // NaN stays NaN
			}
			k = len(t) - 1
		}
		// Measured from the start of the segment, so small x keep their bits.
		u := (v - (float32(k)*(1.0/geluSteps) - geluRange)) * geluSteps
		c := &t[k]
		x[i] = c[0] + u*(c[1]+u*(c[2]+u*c[3]))
	}
}
