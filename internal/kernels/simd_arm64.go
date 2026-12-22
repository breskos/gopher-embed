//go:build goexperiment.simd && arm64 && go1.27

package kernels

import (
	"simd/archsimd"
	"sync"
)

// SIMD reports whether the kernels use vector instructions (ADR-023).
//
// This file is built only with GOEXPERIMENT=simd. It uses the experimental
// package simd/archsimd of the standard library: Go code, no assembly. Every
// kernel performs the same operations in the same order as its pure Go
// variant, with one vector lane per accumulator, so on arm64, where the
// compiler fuses multiply-adds, both give bit-identical results.
const SIMD = true

type f32x4 = archsimd.Float32x4

func dot(a, b []float32) float32 {
	b = b[:len(a)]
	var v0, v1, v2, v3 f32x4
	i := 0
	for ; i+16 <= len(a); i += 16 {
		x, y := (*[16]float32)(a[i:]), (*[16]float32)(b[i:])
		v0 = archsimd.LoadFloat32x4Array((*[4]float32)(x[0:4])).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(y[0:4])), v0)
		v1 = archsimd.LoadFloat32x4Array((*[4]float32)(x[4:8])).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(y[4:8])), v1)
		v2 = archsimd.LoadFloat32x4Array((*[4]float32)(x[8:12])).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(y[8:12])), v2)
		v3 = archsimd.LoadFloat32x4Array((*[4]float32)(x[12:16])).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(y[12:16])), v3)
	}
	var s [4]float32
	v0.Add(v1).Add(v2.Add(v3)).StoreArray(&s)
	sum := (s[0] + s[1]) + (s[2] + s[3])
	for ; i < len(a); i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func dotInt8(a, b []int8) int32 {
	b = b[:len(a)]
	var v0, v1 archsimd.Int32x4
	i := 0
	for ; i+16 <= len(a); i += 16 {
		x := archsimd.LoadInt8x16Array((*[16]int8)(a[i:]))
		y := archsimd.LoadInt8x16Array((*[16]int8)(b[i:]))
		lo, hi := x.MulWidenLo(y), x.HiToLo().MulWidenLo(y.HiToLo())
		v0 = v0.Add(lo.ExtendLo4ToInt32()).Add(hi.ExtendLo4ToInt32())
		v1 = v1.Add(lo.HiToLo().ExtendLo4ToInt32()).Add(hi.HiToLo().ExtendLo4ToInt32())
	}
	var s [4]int32
	v0.Add(v1).StoreArray(&s)
	sum := s[0] + s[1] + s[2] + s[3]
	for ; i < len(a); i++ {
		sum += int32(a[i]) * int32(b[i])
	}
	return sum
}

func softmax(x []float32, scale float32) {
	if len(x) < 8 {
		softmaxGo(x, scale)
		return
	}
	mv := archsimd.LoadFloat32x4Array((*[4]float32)(x))
	i := 4
	for ; i+4 <= len(x); i += 4 {
		mv = mv.Max(archsimd.LoadFloat32x4Array((*[4]float32)(x[i:])))
	}
	m := mv.ReduceMax()
	for ; i < len(x); i++ {
		m = max(m, x[i])
	}
	m = float32(m * scale) // the conversion keeps the compiler from fusing it below

	bc := archsimd.BroadcastFloat32x4
	vs, vm, zero := bc(scale), bc(-m), bc(0)
	lim, log2, half := bc(expMin), bc(expLog2), bc(-0.5)
	c1, c2, one := bc(-expC1), bc(-expC2), bc(1)
	p0, p1, p2, p3, p4, p5 := bc(expP0), bc(expP1), bc(expP2), bc(expP3), bc(expP4), bc(expP5)
	bias := archsimd.BroadcastInt32x4(127)
	var sum f32x4
	for i = 0; i+4 <= len(x); i += 4 {
		p := (*[4]float32)(x[i:])
		v := archsimd.LoadFloat32x4Array(p).MulAdd(vs, vm).Min(zero)
		n := v.MulAdd(log2, half).ConvertToInt32()
		f := n.ConvertToFloat32()
		r := f.MulAdd(c1, v)
		r = f.MulAdd(c2, r)
		z := r.Mul(r)
		y := p0.MulAdd(r, p1)
		y = y.MulAdd(r, p2)
		y = y.MulAdd(r, p3)
		y = y.MulAdd(r, p4)
		y = y.MulAdd(r, p5)
		y = y.MulAdd(z, r).Add(one)
		y = y.Mul(n.Add(bias).ShiftAllLeft(23).ToBits().BitsToFloat32())
		y = y.Masked(v.GreaterEqual(lim))
		y.StoreArray(p)
		sum = sum.Add(y)
	}
	var s [4]float32
	sum.StoreArray(&s)
	for ; i < len(x); i++ {
		e := expNeg(min(x[i]*scale-m, 0))
		x[i] = e
		s[i&3] += e
	}
	inv := 1 / ((s[0] + s[1]) + (s[2] + s[3]))
	vi := bc(inv)
	for i = 0; i+4 <= len(x); i += 4 {
		p := (*[4]float32)(x[i:])
		archsimd.LoadFloat32x4Array(p).Mul(vi).StoreArray(p)
	}
	for ; i < len(x); i++ {
		x[i] *= inv
	}
}

// panelWidth is the number of columns computed together: four vectors.
const panelWidth = 16

// panels is a bounded free list of packing buffers. A sync.Pool would
// empty itself on garbage collection (NFA-013).
var panels struct {
	mu   sync.Mutex
	free [][]float32
}

const maxFreePanels = 64

func getPanel(n int) []float32 {
	panels.mu.Lock()
	defer panels.mu.Unlock()
	for len(panels.free) > 0 {
		last := len(panels.free) - 1
		p := panels.free[last]
		panels.free = panels.free[:last]
		if cap(p) >= n {
			return p[:n]
		}
	}
	return make([]float32, n)
}

func putPanel(p []float32) {
	panels.mu.Lock()
	defer panels.mu.Unlock()
	if len(panels.free) < maxFreePanels {
		panels.free = append(panels.free, p)
	}
}

// transpose4 writes four rows of four values as columns to
// dst[0:4], dst[16:20], dst[32:36] and dst[48:52].
func transpose4(dst *[52]float32, r0, r1, r2, r3 archsimd.Uint32x4) {
	a, b := r0.InterleaveLo(r2), r1.InterleaveLo(r3)
	c, d := r0.InterleaveHi(r2), r1.InterleaveHi(r3)
	a.InterleaveLo(b).BitsToFloat32().StoreArray((*[4]float32)(dst[0:4]))
	a.InterleaveHi(b).BitsToFloat32().StoreArray((*[4]float32)(dst[16:20]))
	c.InterleaveLo(d).BitsToFloat32().StoreArray((*[4]float32)(dst[32:36]))
	c.InterleaveHi(d).BitsToFloat32().StoreArray((*[4]float32)(dst[48:52]))
}

// packPanel stores 16 rows of b (k values each) column by column, so that
// one step over p reads 16 neighbouring values.
func packPanel(dst, b []float32, k int) {
	for g := 0; g < panelWidth; g += 4 {
		b0, b1, b2, b3 := b[g*k:(g+1)*k], b[(g+1)*k:(g+2)*k], b[(g+2)*k:(g+3)*k], b[(g+3)*k:(g+4)*k]
		p := 0
		for ; p+4 <= k; p += 4 {
			transpose4((*[52]float32)(dst[p*panelWidth+g:]),
				archsimd.LoadFloat32x4Array((*[4]float32)(b0[p:])).ToBits(),
				archsimd.LoadFloat32x4Array((*[4]float32)(b1[p:])).ToBits(),
				archsimd.LoadFloat32x4Array((*[4]float32)(b2[p:])).ToBits(),
				archsimd.LoadFloat32x4Array((*[4]float32)(b3[p:])).ToBits())
		}
		for ; p < k; p++ {
			d := dst[p*panelWidth+g : p*panelWidth+g+4]
			d[0], d[1], d[2], d[3] = b0[p], b1[p], b2[p], b3[p]
		}
	}
}

// packPanelInt8 is packPanel for int8 rows, converted to float32.
func packPanelInt8(dst []float32, b []int8, k int) {
	for g := 0; g < panelWidth; g += 4 {
		b0, b1, b2, b3 := b[g*k:(g+1)*k], b[(g+1)*k:(g+2)*k], b[(g+2)*k:(g+3)*k], b[(g+3)*k:(g+4)*k]
		p := 0
		for ; p+16 <= k; p += 16 {
			x0 := archsimd.LoadInt8x16Array((*[16]int8)(b0[p:]))
			x1 := archsimd.LoadInt8x16Array((*[16]int8)(b1[p:]))
			x2 := archsimd.LoadInt8x16Array((*[16]int8)(b2[p:]))
			x3 := archsimd.LoadInt8x16Array((*[16]int8)(b3[p:]))
			for h := 0; h < 16; h += 8 {
				y0, y1, y2, y3 := x0.ExtendLo8ToInt16(), x1.ExtendLo8ToInt16(), x2.ExtendLo8ToInt16(), x3.ExtendLo8ToInt16()
				transpose4((*[52]float32)(dst[(p+h)*panelWidth+g:]),
					y0.ExtendLo4ToInt32().ConvertToFloat32().ToBits(), y1.ExtendLo4ToInt32().ConvertToFloat32().ToBits(),
					y2.ExtendLo4ToInt32().ConvertToFloat32().ToBits(), y3.ExtendLo4ToInt32().ConvertToFloat32().ToBits())
				y0, y1, y2, y3 = y0.HiToLo(), y1.HiToLo(), y2.HiToLo(), y3.HiToLo()
				transpose4((*[52]float32)(dst[(p+h+4)*panelWidth+g:]),
					y0.ExtendLo4ToInt32().ConvertToFloat32().ToBits(), y1.ExtendLo4ToInt32().ConvertToFloat32().ToBits(),
					y2.ExtendLo4ToInt32().ConvertToFloat32().ToBits(), y3.ExtendLo4ToInt32().ConvertToFloat32().ToBits())
				x0, x1, x2, x3 = x0.HiToLo(), x1.HiToLo(), x2.HiToLo(), x3.HiToLo()
			}
		}
		for ; p < k; p++ {
			d := dst[p*panelWidth+g : p*panelWidth+g+4]
			d[0], d[1], d[2], d[3] = float32(b0[p]), float32(b1[p]), float32(b2[p]), float32(b3[p])
		}
	}
}

// panel4 computes four rows of 16 columns: c[r][j] = Σ_p a[r][p]·panel[p][j].
func panel4(c0, c1, c2, c3 *[16]float32, a0, a1, a2, a3, panel []float32) {
	var c00, c01, c02, c03, c10, c11, c12, c13 f32x4
	var c20, c21, c22, c23, c30, c31, c32, c33 f32x4
	k := len(a0)
	a1, a2, a3 = a1[:k], a2[:k], a3[:k]
	for p := range k {
		b := (*[16]float32)(panel)
		panel = panel[16:]
		b0 := archsimd.LoadFloat32x4Array((*[4]float32)(b[0:4]))
		b1 := archsimd.LoadFloat32x4Array((*[4]float32)(b[4:8]))
		b2 := archsimd.LoadFloat32x4Array((*[4]float32)(b[8:12]))
		b3 := archsimd.LoadFloat32x4Array((*[4]float32)(b[12:16]))
		x := archsimd.BroadcastFloat32x4(a0[p])
		c00, c01, c02, c03 = x.MulAdd(b0, c00), x.MulAdd(b1, c01), x.MulAdd(b2, c02), x.MulAdd(b3, c03)
		x = archsimd.BroadcastFloat32x4(a1[p])
		c10, c11, c12, c13 = x.MulAdd(b0, c10), x.MulAdd(b1, c11), x.MulAdd(b2, c12), x.MulAdd(b3, c13)
		x = archsimd.BroadcastFloat32x4(a2[p])
		c20, c21, c22, c23 = x.MulAdd(b0, c20), x.MulAdd(b1, c21), x.MulAdd(b2, c22), x.MulAdd(b3, c23)
		x = archsimd.BroadcastFloat32x4(a3[p])
		c30, c31, c32, c33 = x.MulAdd(b0, c30), x.MulAdd(b1, c31), x.MulAdd(b2, c32), x.MulAdd(b3, c33)
	}
	store16(c0, c00, c01, c02, c03)
	store16(c1, c10, c11, c12, c13)
	store16(c2, c20, c21, c22, c23)
	store16(c3, c30, c31, c32, c33)
}

func panel1(c0 *[16]float32, a0, panel []float32) {
	var c00, c01, c02, c03 f32x4
	for p := range a0 {
		b := (*[16]float32)(panel)
		panel = panel[16:]
		x := archsimd.BroadcastFloat32x4(a0[p])
		c00 = x.MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(b[0:4])), c00)
		c01 = x.MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(b[4:8])), c01)
		c02 = x.MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(b[8:12])), c02)
		c03 = x.MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(b[12:16])), c03)
	}
	store16(c0, c00, c01, c02, c03)
}

func store16(c *[16]float32, v0, v1, v2, v3 f32x4) {
	v0.StoreArray((*[4]float32)(c[0:4]))
	v1.StoreArray((*[4]float32)(c[4:8]))
	v2.StoreArray((*[4]float32)(c[8:12]))
	v3.StoreArray((*[4]float32)(c[12:16]))
}

// panelRows computes rows [i0, i1) of the 16 columns from j.
func panelRows(c, a, panel []float32, n, k, i0, i1, j int) {
	i := i0
	for ; i+4 <= i1; i += 4 {
		panel4((*[16]float32)(c[i*n+j:]), (*[16]float32)(c[(i+1)*n+j:]), (*[16]float32)(c[(i+2)*n+j:]), (*[16]float32)(c[(i+3)*n+j:]),
			a[i*k:(i+1)*k], a[(i+1)*k:(i+2)*k], a[(i+2)*k:(i+3)*k], a[(i+3)*k:(i+4)*k], panel)
	}
	for ; i < i1; i++ {
		panel1((*[16]float32)(c[i*n+j:]), a[i*k:(i+1)*k], panel)
	}
}

// Packing pays off from four rows.
const minPanelRows = 4

func matMulBlock(c, a, b []float32, n, k, i0, i1, j0, j1 int) {
	j := j0
	if i1-i0 >= minPanelRows && j1-j0 >= panelWidth && k > 0 {
		buf := getPanel(k * panelWidth)
		for ; j+panelWidth <= j1; j += panelWidth {
			packPanel(buf, b[j*k:(j+panelWidth)*k], k)
			panelRows(c, a, buf, n, k, i0, i1, j)
		}
		putPanel(buf)
	}
	if j < j1 {
		matMulTransBBlock(c, a, b, n, k, i0, i1, j, j1)
	}
}

func f32i8MulBlock(c, a []float32, b []int8, scale []float32, n, k, i0, i1, j0, j1 int) {
	j := j0
	if i1-i0 >= minPanelRows && j1-j0 >= panelWidth && k > 0 {
		buf := getPanel(k * panelWidth)
		for ; j+panelWidth <= j1; j += panelWidth {
			packPanelInt8(buf, b[j*k:(j+panelWidth)*k], k)
			panelRows(c, a, buf, n, k, i0, i1, j)
			s := scale[j : j+panelWidth]
			for i := i0; i < i1; i++ {
				row := c[i*n+j : i*n+j+panelWidth]
				for l := range row {
					row[l] *= s[l]
				}
			}
		}
		putPanel(buf)
	}
	if j < j1 {
		f32i8Block(c, a, b, scale, n, k, i0, i1, j, j1)
	}
}
