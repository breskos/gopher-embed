package index

// approxThreshold returns the live size from which namespaces get a graph;
// 0 means never.
func (ix *Index) approxThreshold() int {
	switch t := ix.opts.ApproximateFrom; {
	case t < 0:
		return 0
	case t == 0:
		return 5000
	default:
		return t
	}
}

// afterAppend keeps the graph of n in step with an entry appended at the
// end: the graph grows with it, or is built once the namespace is large
// enough. Callers hold the write lock.
func (ix *Index) afterAppend(n *namespace) {
	if n.graph != nil {
		n.graph.add(ix.unitOf(n, len(n.ids)-1))
		return
	}
	ix.buildGraphIfLarge(n)
}

// buildGraphIfLarge builds the graph of n when it has reached the threshold.
func (ix *Index) buildGraphIfLarge(n *namespace) {
	t := ix.approxThreshold()
	if n.graph != nil || t == 0 || n.live < t {
		return
	}
	g, err := newHNSW(ix.opts.Dim, ix.opts.HNSW)
	if err != nil {
		return // options were checked by New
	}
	for i := range n.ids {
		g.add(ix.unitOf(n, i))
	}
	n.graph = g
}

// unitOf returns the unit vector of position i. Float storage uses the
// vector itself; int8 storage without float copies uses the dequantized
// vector, which the graph approximates.
func (ix *Index) unitOf(n *namespace, i int) []float32 {
	dim := ix.opts.Dim
	out := make([]float32, dim)
	if ix.keepFloat() {
		for k, x := range n.vecs[i*dim : (i+1)*dim] {
			out[k] = x * n.invNorm[i]
		}
		return out
	}
	for k, q := range n.q[i*dim : (i+1)*dim] {
		out[k] = float32(q) * n.scale[i]
	}
	return out
}
