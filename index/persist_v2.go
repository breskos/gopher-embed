package index

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"unsafe"
)

// Format version 2 stores every namespace column by column (IDX-040). The
// vectors are raw little-endian float32 and int8 blocks, aligned to 4 bytes
// relative to the payload start, so that a memory-mapped file can serve them
// without a copy (ENC-013, ADR-016). Deleted entries are kept in place with
// a flag, so that the HNSW graph, whose nodes are positions, stays valid.
//
// Namespace block (in this order):
//
//	u32 count
//	align 4; count × dim float32            (if float storage or KeepFloat)
//	count × dim int8                        (if int8 storage)
//	align 4; count × float32 scale          (if int8 storage)
//	count × float32 1/‖v‖
//	count × u8 deleted flag (always 0)
//	count × str id
//	count × meta
//	u8 0 (reserved for a graph block, which is not written)
//
// Deleted entries are not written; the deleted flags are kept in the format
// so that a later version can store them.

// align pads the writer to a multiple of n bytes from the payload start.
func (w *writer) align(n int) {
	for w.buf.Len()%n != 0 {
		w.buf.WriteByte(0)
	}
}

// writeNamespaceV2 writes a namespace. Without a graph it writes the live
// entries in ID order, so the file depends only on the content (IDX-042).
// With a graph, every position is written in memory order, deleted flags
// included, because the graph's nodes are positions; the file then depends
// on the insertion history as well (see ADR-010).
func (ix *Index) writeNamespaceV2(w *writer, n *namespace) error {
	dim := ix.opts.Dim
	var order []int
	if n.graph == nil {
		order = n.order()
	} else {
		order = make([]int, len(n.ids))
		for i := range order {
			order[i] = i
		}
	}
	w.u32(uint32(len(order)))
	w.align(4)
	if ix.keepFloat() {
		for _, i := range order {
			for _, x := range n.vecs[i*dim : (i+1)*dim] {
				w.u32(math.Float32bits(x))
			}
		}
	}
	if ix.opts.Storage == Int8 {
		for _, i := range order {
			for _, x := range n.q[i*dim : (i+1)*dim] {
				w.buf.WriteByte(byte(x))
			}
		}
		w.align(4)
		for _, i := range order {
			w.u32(math.Float32bits(n.scale[i]))
		}
	}
	for _, i := range order {
		w.u32(math.Float32bits(n.invNorm[i]))
	}
	for _, i := range order {
		if n.deleted[i] {
			w.buf.WriteByte(1)
		} else {
			w.buf.WriteByte(0)
		}
	}
	for _, i := range order {
		w.str(n.ids[i])
	}
	for _, i := range order {
		w.meta(n.meta[i])
	}
	if n.graph == nil {
		w.buf.WriteByte(0)
		return nil
	}
	if n.graph.len() != len(order) {
		return fmt.Errorf("index: graph has %d nodes for %d positions", n.graph.len(), len(order))
	}
	w.buf.WriteByte(1)
	return writeGraph(w, n.graph)
}

// writeGraph writes the parameters, random state, entry point, levels and
// neighbour lists of a graph. The unit vectors are not written: they are
// derived from the stored vectors.
func writeGraph(w *writer, g *hnsw) error {
	w.u32(uint32(g.opts.M))
	w.u32(uint32(g.opts.EfConstruction))
	w.u32(uint32(g.opts.EfSearch))
	w.u64(g.opts.Seed)
	state, err := g.pcg.MarshalBinary()
	if err != nil {
		return err
	}
	w.buf.WriteByte(byte(len(state)))
	w.buf.Write(state)
	w.u32(uint32(int32(g.enter)))
	w.u32(uint32(g.top))
	for _, l := range g.level {
		if l > 255 {
			return fmt.Errorf("index: graph level %d too large", l)
		}
		w.buf.WriteByte(byte(l))
	}
	for i := range g.level {
		for _, nb := range g.links[i] {
			w.u32(uint32(len(nb)))
			for _, x := range nb {
				w.u32(uint32(x))
			}
		}
	}
	return nil
}

// readerV2 helps decode version 2 blocks. Views into the payload are used
// only when the payload is mapped and aligned.
type readerV2 struct {
	*reader
	view bool
}

func (r *readerV2) align(n int) {
	if r.err != nil {
		return
	}
	for r.off%n != 0 {
		r.bytes(1)
	}
}

// floats returns count float32 values of the next 4·count bytes.
func (r *readerV2) floats(count int) []float32 {
	raw := r.bytes(4 * count)
	if raw == nil {
		return nil
	}
	if r.view && littleEndianHost() && uintptr(unsafe.Pointer(&raw[0]))%4 == 0 {
		if count == 0 {
			return []float32{}
		}
		return unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), count)
	}
	out := make([]float32, count)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// int8s returns count int8 values, as a view when possible.
func (r *readerV2) int8s(count int) []int8 {
	raw := r.bytes(count)
	if raw == nil {
		return nil
	}
	if r.view && count > 0 {
		return unsafe.Slice((*int8)(unsafe.Pointer(&raw[0])), count)
	}
	out := make([]int8, count)
	for i, b := range raw {
		out[i] = int8(b)
	}
	return out
}

func littleEndianHost() bool {
	x := uint16(1)
	return *(*byte)(unsafe.Pointer(&x)) == 1
}

// decodeNamespaceV2 reads one namespace block into a new namespace of ix.
func (ix *Index) decodeNamespaceV2(r *readerV2, name string) (*namespace, error) {
	dim := ix.opts.Dim
	count := int(r.u32())
	// Every entry needs at least a flag, an ID length and metadata.
	if r.err != nil || count < 0 || count > r.remaining()/9 {
		return nil, fmt.Errorf("%w: namespace %q has an implausible entry count", ErrCorruptFile, name)
	}
	n := &namespace{pos: make(map[string]int, count)}
	r.align(4)
	if ix.keepFloat() {
		n.vecs = r.floats(count * dim)
	}
	if ix.opts.Storage == Int8 {
		n.q = r.int8s(count * dim)
		r.align(4)
		n.scale = r.floats(count)
	}
	n.invNorm = r.floats(count)
	dead := r.bytes(count)
	if r.err != nil {
		return nil, r.err
	}
	n.ids = make([]string, count)
	n.meta = make([]Metadata, count)
	n.deleted = make([]bool, count)
	for i := range count {
		switch dead[i] {
		case 0:
		case 1:
			n.deleted[i] = true
		default:
			return nil, fmt.Errorf("%w: namespace %q: bad deleted flag", ErrCorruptFile, name)
		}
	}
	for i := range count {
		id := r.str()
		if r.err != nil {
			return nil, r.err
		}
		if id == "" {
			return nil, fmt.Errorf("%w: namespace %q: empty ID", ErrCorruptFile, name)
		}
		n.ids[i] = id
		if !n.deleted[i] {
			if _, dup := n.pos[id]; dup {
				return nil, fmt.Errorf("%w: namespace %q: ID %q twice", ErrCorruptFile, name, id)
			}
			n.pos[id] = i
			n.live++
		}
	}
	for i := range count {
		n.meta[i] = r.meta()
		if r.err != nil {
			return nil, r.err
		}
	}
	for i := range count {
		if math.IsNaN(float64(n.invNorm[i])) || math.IsInf(float64(n.invNorm[i]), 0) || n.invNorm[i] < 0 {
			return nil, fmt.Errorf("%w: namespace %q: bad norm at %d", ErrCorruptFile, name, i)
		}
	}
	flag := r.bytes(1)
	if r.err != nil {
		return nil, r.err
	}
	switch flag[0] {
	case 0:
	case 1:
		g, err := ix.decodeGraph(r, n, count)
		if err != nil {
			return nil, fmt.Errorf("%w: namespace %q: %v", ErrCorruptFile, name, err)
		}
		n.graph = g
	default:
		return nil, fmt.Errorf("%w: namespace %q: bad graph flag", ErrCorruptFile, name)
	}
	return n, r.err
}

// decodeNamespacesV2 reads every namespace block of a version 2 payload.
func decodeNamespacesV2(rd *reader, names []string, ix *Index, opts LoadOptions) error {
	r := &readerV2{reader: rd, view: opts.mapped}
	for _, name := range names {
		if name == "" {
			return fmt.Errorf("%w: empty namespace name", ErrCorruptFile)
		}
		if _, dup := ix.ns[name]; dup {
			return fmt.Errorf("%w: namespace %q appears twice", ErrCorruptFile, name)
		}
		n, err := ix.decodeNamespaceV2(r, name)
		if err != nil {
			return err
		}
		ix.ns[name] = n
		// Graphs are derived data: a file without one gets it back here if
		// the namespace is large enough.
		ix.buildGraphIfLarge(n)
	}
	if rd.remaining() != 0 {
		return fmt.Errorf("%w: %d bytes after the last namespace", ErrCorruptFile, rd.remaining())
	}
	return nil
}

// decodeGraph reads a graph block and checks it against the namespace.
func (ix *Index) decodeGraph(r *readerV2, n *namespace, count int) (*hnsw, error) {
	m, efc, efs := int(r.u32()), int(r.u32()), int(r.u32())
	seed := r.u64()
	stateLen := r.bytes(1)
	if r.err != nil {
		return nil, r.err
	}
	state := r.bytes(int(stateLen[0]))
	enter := int(int32(r.u32()))
	top := int(r.u32())
	if r.err != nil {
		return nil, r.err
	}
	opts, err := hnswDefaults(HNSWOptions{M: m, EfConstruction: efc, EfSearch: efs, Seed: seed})
	if err != nil {
		return nil, err
	}
	pcg := new(rand.PCG)
	if err := pcg.UnmarshalBinary(state); err != nil {
		return nil, fmt.Errorf("graph random state: %v", err)
	}
	g := &hnsw{opts: opts, dim: ix.opts.Dim, enter: enter, top: top, pcg: pcg, rng: rand.New(pcg),
		mult: 1 / math.Log(float64(opts.M))}
	raw := r.bytes(count)
	if r.err != nil {
		return nil, r.err
	}
	g.level = make([]int, count)
	for i, b := range raw {
		g.level[i] = int(b)
		if int(b) > top {
			return nil, fmt.Errorf("node %d above the top level", i)
		}
	}
	if count == 0 {
		if enter != -1 {
			return nil, fmt.Errorf("empty graph with entry %d", enter)
		}
	} else if enter < 0 || enter >= count || g.level[enter] != top {
		return nil, fmt.Errorf("entry %d does not have top level %d", enter, top)
	}
	g.links = make([][][]int32, count)
	for i := range count {
		g.links[i] = make([][]int32, g.level[i]+1)
		for l := range g.links[i] {
			k := int(r.u32())
			if r.err != nil || k < 0 || k > r.remaining()/4 {
				return nil, fmt.Errorf("node %d layer %d: bad link count", i, l)
			}
			nb := make([]int32, k)
			for j := range nb {
				x := int32(r.u32())
				if x < 0 || int(x) >= count || g.level[x] < l {
					return nil, fmt.Errorf("node %d layer %d: bad neighbour %d", i, l, x)
				}
				nb[j] = x
			}
			g.links[i][l] = nb
		}
	}
	if r.err != nil {
		return nil, r.err
	}
	// The unit vectors are derived from the stored vectors.
	g.vecs = make([]float32, 0, count*g.dim)
	for i := range count {
		g.vecs = append(g.vecs, ix.unitOf(n, i)...)
	}
	return g, nil
}
