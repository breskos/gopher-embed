package index

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"

	"github.com/breskos/gopher-embed/vec"
)

// Errors of the package. Callers match them with errors.Is (API-003).
var (
	// ErrDimensionMismatch means a vector has another length than the index.
	ErrDimensionMismatch = errors.New("index: vector dimension does not match the index")
	// ErrModelMismatch means vectors or a query come from another model than
	// the index (LP-5).
	ErrModelMismatch = errors.New("index: model ID does not match the index")
	// ErrCorruptFile means an index file is damaged or not an index.
	ErrCorruptFile = errors.New("index: corrupt index file")
	// ErrInvalid means invalid arguments: empty IDs or namespaces, NaN in
	// vectors, untyped metadata, unknown namespaces.
	ErrInvalid = errors.New("index: invalid argument")
)

// Storage is how vectors are kept in memory and in files (IDX-030).
type Storage uint8

const (
	// Float32 stores vectors as given.
	Float32 Storage = iota
	// Int8 stores vectors quantized with one scale per vector (ENC-072): a
	// quarter of the memory. With KeepFloat the float32 vectors are kept as
	// well and the best candidates are rescored with them.
	Int8
)

func (s Storage) String() string {
	if s == Int8 {
		return "int8"
	}
	return "float32"
}

// Options configure a new index.
type Options struct {
	// ModelID identifies the model that produced the vectors, e.g. the
	// embed.Model.ModelID (LP-5, IDX-005). Required.
	ModelID string
	// Dim is the vector dimension. Required.
	Dim int
	// Storage selects float32 (default) or int8 vectors.
	Storage Storage
	// KeepFloat keeps float32 vectors next to int8 ones for rescoring.
	KeepFloat bool
	// CompactRatio is the share of deleted entries in a namespace above
	// which it is compacted automatically (IDX-031); 0 means 0.25, a value
	// ≥ 1 disables automatic compaction.
	CompactRatio float64
	// ApproximateFrom is the number of live entries from which a namespace
	// is searched with HNSW instead of exactly (IDX-021, IDX-023); 0 means
	// 5,000, a negative value disables HNSW. Results of HNSW are approximate
	// (IDX-022).
	ApproximateFrom int
	// HNSW holds the graph parameters used when a namespace switches.
	HNSW HNSWOptions
}

// Entry is one stored item (IDX-001).
type Entry struct {
	// ID is unique within its namespace.
	ID     string
	Vector []float32
	Meta   Metadata
}

// Index stores vectors with IDs and metadata in namespaces and finds the
// most similar ones (IDX-001 ff.). It is safe for concurrent use: many
// readers search at the same time, writers wait for them (IDX-015).
type Index struct {
	mu   sync.RWMutex
	opts Options
	ns   map[string]*namespace
	// removed namespaces whose files must be deleted by SaveDir.
	removed map[string]bool
}

// namespace holds the entries of one namespace in insertion order, with
// deleted entries marked until compaction (IDX-031).
type namespace struct {
	ids     []string
	vecs    []float32 // n × dim, float32 storage or KeepFloat
	invNorm []float32 // 1/‖v‖, 0 for a zero vector
	q       []int8    // n × dim, int8 storage (normalized vector)
	scale   []float32
	meta    []Metadata
	deleted []bool
	pos     map[string]int
	live    int
	dirty   bool
	// graph is the HNSW graph over all positions of the namespace, nil
	// below ApproximateFrom. Node i is position i (derived data, rebuilt
	// after loading and compaction).
	graph *hnsw
}

// New creates an empty index.
func New(opts Options) (*Index, error) {
	if opts.ModelID == "" {
		return nil, fmt.Errorf("%w: Options.ModelID is required (LP-5)", ErrInvalid)
	}
	if opts.Dim <= 0 || opts.Dim > 1<<16 {
		return nil, fmt.Errorf("%w: dimension %d", ErrInvalid, opts.Dim)
	}
	if opts.Storage != Float32 && opts.Storage != Int8 {
		return nil, fmt.Errorf("%w: storage %d", ErrInvalid, opts.Storage)
	}
	if opts.CompactRatio == 0 {
		opts.CompactRatio = 0.25
	}
	return &Index{opts: opts, ns: map[string]*namespace{}, removed: map[string]bool{}}, nil
}

// ModelID returns the model ID of the index.
func (ix *Index) ModelID() string { return ix.opts.ModelID }

// Dim returns the vector dimension.
func (ix *Index) Dim() int { return ix.opts.Dim }

// Options returns the options of the index.
func (ix *Index) Options() Options { return ix.opts }

func (ix *Index) keepFloat() bool { return ix.opts.Storage == Float32 || ix.opts.KeepFloat }

// CheckModel returns ErrModelMismatch unless modelID is the model of the
// index. Use it before adding vectors from an embedder (LP-5).
func (ix *Index) CheckModel(modelID string) error {
	if modelID != ix.opts.ModelID {
		return fmt.Errorf("%w: index has %q, vectors come from %q", ErrModelMismatch, ix.opts.ModelID, modelID)
	}
	return nil
}

func (ix *Index) checkVector(v []float32) error {
	if len(v) != ix.opts.Dim {
		return fmt.Errorf("%w: %d, index has %d", ErrDimensionMismatch, len(v), ix.opts.Dim)
	}
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return fmt.Errorf("%w: vector contains NaN or Inf", ErrInvalid)
		}
	}
	return nil
}

func (ix *Index) namespace(name string, create bool) *namespace {
	n := ix.ns[name]
	if n == nil && create {
		n = &namespace{pos: map[string]int{}}
		ix.ns[name] = n
		delete(ix.removed, name)
	}
	return n
}

// Upsert inserts entries into a namespace, replacing entries with the same
// ID (IDX-010). Vectors and metadata are copied. All entries are checked
// before any is stored.
func (ix *Index) Upsert(ns string, entries ...Entry) error {
	if ns == "" {
		return fmt.Errorf("%w: empty namespace", ErrInvalid)
	}
	for _, e := range entries {
		if e.ID == "" {
			return fmt.Errorf("%w: empty ID", ErrInvalid)
		}
		if err := ix.checkVector(e.Vector); err != nil {
			return fmt.Errorf("entry %q: %w", e.ID, err)
		}
		if err := e.Meta.validate(); err != nil {
			return fmt.Errorf("entry %q: %w", e.ID, err)
		}
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	n := ix.namespace(ns, true)
	for _, e := range entries {
		ix.add(n, e.ID, e.Vector, e.Meta.Clone())
	}
	n.dirty = true
	ix.maybeCompact(n)
	return nil
}

// add appends an entry and marks an older entry with the same ID deleted.
func (ix *Index) add(n *namespace, id string, v []float32, meta Metadata) {
	if old, ok := n.pos[id]; ok && !n.deleted[old] {
		n.deleted[old] = true
		n.live--
	}
	dim := ix.opts.Dim
	inv := invNorm(v)
	if ix.keepFloat() {
		n.vecs = append(n.vecs, v...)
	}
	if ix.opts.Storage == Int8 {
		unit := make([]float32, dim)
		for k, x := range v {
			unit[k] = x * inv
		}
		q := vec.QuantizeInt8(vec.Int8{}, unit)
		n.q = append(n.q, q.Values...)
		n.scale = append(n.scale, q.Scale)
	}
	n.invNorm = append(n.invNorm, inv)
	n.ids = append(n.ids, id)
	n.meta = append(n.meta, meta)
	n.deleted = append(n.deleted, false)
	n.pos[id] = len(n.ids) - 1
	n.live++
	ix.afterAppend(n)
}

// invNorm returns 1/‖v‖, or 0 for a zero vector.
func invNorm(v []float32) float32 {
	if n := vec.Norm(v); n > 0 {
		return 1 / n
	}
	return 0
}

// Delete removes entries by ID and returns how many existed. Entries are
// marked deleted and removed by compaction (IDX-031).
func (ix *Index) Delete(ns string, ids ...string) int {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	n := ix.ns[ns]
	if n == nil {
		return 0
	}
	count := 0
	for _, id := range ids {
		if i, ok := n.pos[id]; ok && !n.deleted[i] {
			n.deleted[i] = true
			delete(n.pos, id)
			n.live--
			count++
		}
	}
	if count > 0 {
		n.dirty = true
		ix.maybeCompact(n)
	}
	return count
}

// Get returns a copy of an entry. With int8 storage and without KeepFloat,
// the vector is the dequantized unit vector.
func (ix *Index) Get(ns, id string) (Entry, bool) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	n := ix.ns[ns]
	if n == nil {
		return Entry{}, false
	}
	i, ok := n.pos[id]
	if !ok || n.deleted[i] {
		return Entry{}, false
	}
	return ix.entry(n, i), true
}

func (ix *Index) entry(n *namespace, i int) Entry {
	dim := ix.opts.Dim
	e := Entry{ID: n.ids[i], Meta: n.meta[i].Clone(), Vector: make([]float32, dim)}
	if ix.keepFloat() {
		copy(e.Vector, n.vecs[i*dim:(i+1)*dim])
	} else {
		vec.Int8{Values: n.q[i*dim : (i+1)*dim], Scale: n.scale[i]}.Dequantize(e.Vector)
	}
	return e
}

// Len returns the number of entries in a namespace.
func (ix *Index) Len(ns string) int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	if n := ix.ns[ns]; n != nil {
		return n.live
	}
	return 0
}

// Namespaces returns the names of all namespaces, sorted.
func (ix *Index) Namespaces() []string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	out := make([]string, 0, len(ix.ns))
	for name := range ix.ns {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// Range calls fn for every entry of a namespace in ID order until fn
// returns false. The index is read-locked meanwhile; fn must not modify it.
func (ix *Index) Range(ns string, fn func(Entry) bool) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	n := ix.ns[ns]
	if n == nil {
		return
	}
	for _, i := range n.order() {
		if !fn(ix.entry(n, i)) {
			return
		}
	}
}

// order returns the positions of live entries sorted by ID (IDX-042).
func (n *namespace) order() []int {
	idx := make([]int, 0, n.live)
	for i := range n.ids {
		if !n.deleted[i] {
			idx = append(idx, i)
		}
	}
	sort.Slice(idx, func(a, b int) bool { return n.ids[idx[a]] < n.ids[idx[b]] })
	return idx
}

// DeleteNamespace removes a namespace with all entries (IDX-014).
func (ix *Index) DeleteNamespace(ns string) bool {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if _, ok := ix.ns[ns]; !ok {
		return false
	}
	delete(ix.ns, ns)
	ix.removed[ns] = true
	return true
}

// CopyNamespace copies all entries of src into dst, replacing entries with
// the same IDs (IDX-014).
func (ix *Index) CopyNamespace(src, dst string) error {
	if dst == "" {
		return fmt.Errorf("%w: empty namespace", ErrInvalid)
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	s := ix.ns[src]
	if s == nil {
		return fmt.Errorf("%w: namespace %q does not exist", ErrInvalid, src)
	}
	if src == dst {
		return nil
	}
	d := ix.namespace(dst, true)
	for _, i := range s.order() {
		e := ix.entry(s, i)
		ix.addEntryExact(d, s, i, e)
	}
	d.dirty = true
	return nil
}

// addEntryExact copies entry i of s into d without requantizing, so int8
// vectors stay bit-identical.
func (ix *Index) addEntryExact(d, s *namespace, i int, e Entry) {
	dim := ix.opts.Dim
	if old, ok := d.pos[e.ID]; ok && !d.deleted[old] {
		d.deleted[old] = true
		d.live--
	}
	if ix.keepFloat() {
		d.vecs = append(d.vecs, s.vecs[i*dim:(i+1)*dim]...)
	}
	if ix.opts.Storage == Int8 {
		d.q = append(d.q, s.q[i*dim:(i+1)*dim]...)
		d.scale = append(d.scale, s.scale[i])
	}
	d.invNorm = append(d.invNorm, s.invNorm[i])
	d.ids = append(d.ids, e.ID)
	d.meta = append(d.meta, e.Meta)
	d.deleted = append(d.deleted, false)
	d.pos[e.ID] = len(d.ids) - 1
	d.live++
	ix.afterAppend(d)
}

// RenameNamespace renames src to dst. dst must not exist (IDX-014).
func (ix *Index) RenameNamespace(src, dst string) error {
	if dst == "" {
		return fmt.Errorf("%w: empty namespace", ErrInvalid)
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	s := ix.ns[src]
	if s == nil {
		return fmt.Errorf("%w: namespace %q does not exist", ErrInvalid, src)
	}
	if src == dst {
		return nil
	}
	if _, ok := ix.ns[dst]; ok {
		return fmt.Errorf("%w: namespace %q already exists", ErrInvalid, dst)
	}
	delete(ix.ns, src)
	ix.removed[src] = true
	ix.ns[dst] = s
	delete(ix.removed, dst)
	s.dirty = true
	return nil
}

// Compact removes deleted entries from the given namespaces, or from all if
// none are given (IDX-031).
func (ix *Index) Compact(namespaces ...string) {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if len(namespaces) == 0 {
		for _, n := range ix.ns {
			ix.compact(n)
		}
		return
	}
	for _, name := range namespaces {
		if n := ix.ns[name]; n != nil {
			ix.compact(n)
		}
	}
}

func (ix *Index) maybeCompact(n *namespace) {
	if ix.opts.CompactRatio >= 1 || len(n.ids) < 64 {
		return
	}
	if float64(len(n.ids)-n.live)/float64(len(n.ids)) > ix.opts.CompactRatio {
		ix.compact(n)
	}
}

// compact rewrites a namespace without deleted entries, keeping the
// insertion order of the live ones.
func (ix *Index) compact(n *namespace) {
	if n.live == len(n.ids) {
		return
	}
	dim := ix.opts.Dim
	c := &namespace{pos: make(map[string]int, n.live), dirty: true}
	for i := range n.ids {
		if n.deleted[i] {
			continue
		}
		if ix.keepFloat() {
			c.vecs = append(c.vecs, n.vecs[i*dim:(i+1)*dim]...)
		}
		if ix.opts.Storage == Int8 {
			c.q = append(c.q, n.q[i*dim:(i+1)*dim]...)
			c.scale = append(c.scale, n.scale[i])
		}
		c.invNorm = append(c.invNorm, n.invNorm[i])
		c.ids = append(c.ids, n.ids[i])
		c.meta = append(c.meta, n.meta[i])
		c.deleted = append(c.deleted, false)
		c.pos[n.ids[i]] = len(c.ids) - 1
		c.live++
	}
	*n = *c
	ix.buildGraphIfLarge(n)
}

// Stats describes a namespace.
type Stats struct {
	Live, Deleted int
	// Bytes is the approximate memory of vectors and IDs.
	Bytes int
}

// Stats returns statistics of a namespace.
func (ix *Index) Stats(ns string) Stats {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	n := ix.ns[ns]
	if n == nil {
		return Stats{}
	}
	b := 4*len(n.vecs) + len(n.q) + 4*len(n.scale) + 4*len(n.invNorm)
	for _, id := range n.ids {
		b += len(id) + 16
	}
	return Stats{Live: n.live, Deleted: len(n.ids) - n.live, Bytes: b}
}
