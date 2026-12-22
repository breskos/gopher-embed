package kernels

// MatMulF32I8TransB computes c = a · (diag(scale) · b)ᵀ: a is a float32
// m×k matrix, b an int8 n×k matrix with one scale per row (per output
// channel). This is weight-only int8 quantization: weights take a quarter
// of the memory, the arithmetic stays float32 (ENC-040, ADR-013).
//
// c[i][j] = scale[j] · Σ_p a[i][p]·float32(b[j][p]), summed in order with
// one accumulator per element, so results do not depend on the partition
// or the number of workers.
func MatMulF32I8TransB(c, a []float32, b []int8, scale []float32, m, n, k, workers int) {
	if m < 0 || n < 0 || k < 0 {
		panic("kernels: MatMulF32I8TransB: negative dimension")
	}
	if len(a) < m*k || len(b) < n*k || len(c) < m*n || len(scale) < n {
		panic("kernels: MatMulF32I8TransB: buffer too small")
	}
	if m == 0 || n == 0 {
		return
	}
	if m*n*k < 1<<15 {
		workers = 1
	}
	parallelBlocks(m, n, workers, func(i0, i1, j0, j1 int) {
		f32i8MulBlock(c, a, b, scale, n, k, i0, i1, j0, j1)
	})
}

func f32i8Block(c, a []float32, b []int8, scale []float32, n, k, i0, i1, j0, j1 int) {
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
			var c00, c01, c02, c03, c10, c11, c12, c13 float32
			var c20, c21, c22, c23, c30, c31, c32, c33 float32
			for p := range k {
				x0, x1, x2, x3 := a0[p], a1[p], a2[p], a3[p]
				y0, y1, y2, y3 := float32(b0[p]), float32(b1[p]), float32(b2[p]), float32(b3[p])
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
			s0, s1, s2, s3 := scale[j], scale[j+1], scale[j+2], scale[j+3]
			r0 := c[(i+0)*n+j : (i+0)*n+j+4 : (i+0)*n+j+4]
			r1 := c[(i+1)*n+j : (i+1)*n+j+4 : (i+1)*n+j+4]
			r2 := c[(i+2)*n+j : (i+2)*n+j+4 : (i+2)*n+j+4]
			r3 := c[(i+3)*n+j : (i+3)*n+j+4 : (i+3)*n+j+4]
			r0[0], r0[1], r0[2], r0[3] = c00*s0, c01*s1, c02*s2, c03*s3
			r1[0], r1[1], r1[2], r1[3] = c10*s0, c11*s1, c12*s2, c13*s3
			r2[0], r2[1], r2[2], r2[3] = c20*s0, c21*s1, c22*s2, c23*s3
			r3[0], r3[1], r3[2], r3[3] = c30*s0, c31*s1, c32*s2, c33*s3
		}
		for ; j < j1; j++ {
			bj := b[j*k : (j+1)*k : (j+1)*k]
			var s0, s1, s2, s3 float32
			for p := range k {
				y := float32(bj[p])
				s0 += a0[p] * y
				s1 += a1[p] * y
				s2 += a2[p] * y
				s3 += a3[p] * y
			}
			sc := scale[j]
			c[(i+0)*n+j] = s0 * sc
			c[(i+1)*n+j] = s1 * sc
			c[(i+2)*n+j] = s2 * sc
			c[(i+3)*n+j] = s3 * sc
		}
	}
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
				s0 += x * float32(b0[p])
				s1 += x * float32(b1[p])
				s2 += x * float32(b2[p])
				s3 += x * float32(b3[p])
			}
			r := c[i*n+j : i*n+j+4 : i*n+j+4]
			r[0], r[1], r[2], r[3] = s0*scale[j], s1*scale[j+1], s2*scale[j+2], s3*scale[j+3]
		}
		for ; j < j1; j++ {
			bj := b[j*k : (j+1)*k : (j+1)*k]
			var s float32
			for p := range k {
				s += ai[p] * float32(bj[p])
			}
			c[i*n+j] = s * scale[j]
		}
	}
}

// MatMulF32I8Naive is the reference triple loop.
func MatMulF32I8Naive(c, a []float32, b []int8, scale []float32, m, n, k int) {
	for i := range m {
		for j := range n {
			var s float32
			for p := range k {
				s += a[i*k+p] * float32(b[j*k+p])
			}
			c[i*n+j] = s * scale[j]
		}
	}
}
