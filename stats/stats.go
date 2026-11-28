// Package stats records how long the operations of gopher-embed take, so an
// application can show the speed of the models and of its own calls.
//
// The packages embed, rerank and nli record every call into Default. An
// application reads the figures with Snapshot, typically on a timer:
//
//	ticker := time.NewTicker(10 * time.Second)
//	for range ticker.C {
//		s := stats.Snapshot()
//		// render s.Ops, s.Runtime
//	}
//
// Probe runs a fixed workload several times and records it under its own
// name. It gives the same measurement on every call, independent of the
// application's traffic. See docs/guide-stats.md.
//
// Each operation keeps its totals since the last Reset and a window of the
// last Window calls for percentiles and throughput. Recording costs a mutex
// and a few arithmetic operations per call. The package uses only the
// standard library.
package stats

import (
	"context"
	"runtime"
	"sort"
	"sync"
	"time"
)

// Operation names used by gopher-embed. Applications may add their own.
const (
	OpEmbed     = "embed"  // embed.Model.Embed, items = texts
	OpRerank    = "rerank" // rerank.Reranker.Score, items = passages
	OpNLI       = "nli"    // nli.Model.ClassifyBatch, items = pairs
	ProbePrefix = "probe:" // Probe(name) records under "probe:" + name
)

// Window is the number of recent calls per operation kept for percentiles
// and throughput.
const Window = 256

// Default is the recorder that the gopher-embed packages write to.
var Default = NewRecorder(Window)

// Recorder keeps the figures of a set of operations. It is safe for
// concurrent use.
type Recorder struct {
	mu     sync.Mutex
	window int
	ops    map[string]*series
}

type sample struct {
	d     time.Duration
	items int
}

type series struct {
	calls, items uint64
	total        time.Duration
	last         time.Time
	ring         []sample // last window calls, oldest first once full
	next         int
}

// NewRecorder returns an empty recorder that keeps the last window calls per
// operation. window below 1 is set to 1.
func NewRecorder(window int) *Recorder {
	if window < 1 {
		window = 1
	}
	return &Recorder{window: window, ops: map[string]*series{}}
}

// Record adds one call of op that took d and processed items items (for
// example texts or pairs). A negative items count is recorded as zero.
func (r *Recorder) Record(op string, items int, d time.Duration) {
	if items < 0 {
		items = 0
	}
	now := time.Now()
	r.mu.Lock()
	defer r.mu.Unlock()
	s := r.ops[op]
	if s == nil {
		s = &series{}
		r.ops[op] = s
	}
	s.calls++
	s.items += uint64(items)
	s.total += d
	s.last = now
	if len(s.ring) < r.window {
		s.ring = append(s.ring, sample{d, items})
	} else {
		s.ring[s.next] = sample{d, items}
		s.next = (s.next + 1) % r.window
	}
}

// Reset forgets all operations.
func (r *Recorder) Reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ops = map[string]*series{}
}

// Report is the state of a recorder at one moment.
type Report struct {
	Time    time.Time `json:"time"`
	Ops     []OpStats `json:"ops"`
	Runtime Runtime   `json:"runtime"`
}

// OpStats are the figures of one operation.
type OpStats struct {
	Name  string    `json:"name"`
	Calls uint64    `json:"calls"`
	Items uint64    `json:"items"`
	Last  time.Time `json:"last"`
	// Total is the time spent since the last Reset.
	Total time.Duration `json:"total_ns"`
	// Window statistics over the last calls (at most Window).
	WindowCalls int `json:"window_calls"`
	// P50 and P95 are per-call durations over the window.
	P50 time.Duration `json:"p50_ns"`
	P95 time.Duration `json:"p95_ns"`
	// PerItem is the mean time per item over the window.
	PerItem time.Duration `json:"per_item_ns"`
	// ItemsPerSecond is the throughput over the window: items divided by the
	// time those calls took. Zero if the window has no time.
	ItemsPerSecond float64 `json:"items_per_second"`
}

// Runtime describes the process the figures were taken in.
type Runtime struct {
	GOMAXPROCS   int    `json:"gomaxprocs"`
	NumCPU       int    `json:"num_cpu"`
	GOOS         string `json:"goos"`
	GOARCH       string `json:"goarch"`
	HeapBytes    uint64 `json:"heap_bytes"`
	NumGoroutine int    `json:"num_goroutine"`
}

// Snapshot returns the current figures, operations sorted by name.
func (r *Recorder) Snapshot() Report {
	r.mu.Lock()
	ops := make([]OpStats, 0, len(r.ops))
	for name, s := range r.ops {
		ops = append(ops, s.stats(name))
	}
	r.mu.Unlock()
	sort.Slice(ops, func(i, j int) bool { return ops[i].Name < ops[j].Name })

	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return Report{
		Time: time.Now(),
		Ops:  ops,
		Runtime: Runtime{
			GOMAXPROCS:   runtime.GOMAXPROCS(0),
			NumCPU:       runtime.NumCPU(),
			GOOS:         runtime.GOOS,
			GOARCH:       runtime.GOARCH,
			HeapBytes:    ms.HeapAlloc,
			NumGoroutine: runtime.NumGoroutine(),
		},
	}
}

func (s *series) stats(name string) OpStats {
	out := OpStats{Name: name, Calls: s.calls, Items: s.items, Last: s.last, Total: s.total, WindowCalls: len(s.ring)}
	if len(s.ring) == 0 {
		return out
	}
	durs := make([]time.Duration, len(s.ring))
	var sum time.Duration
	var items int
	for i, sm := range s.ring {
		durs[i] = sm.d
		sum += sm.d
		items += sm.items
	}
	sort.Slice(durs, func(i, j int) bool { return durs[i] < durs[j] })
	out.P50 = percentile(durs, 0.50)
	out.P95 = percentile(durs, 0.95)
	if items > 0 {
		out.PerItem = sum / time.Duration(items)
	}
	if sum > 0 {
		out.ItemsPerSecond = float64(items) / sum.Seconds()
	}
	return out
}

// percentile returns the nearest-rank percentile of sorted durations.
func percentile(sorted []time.Duration, p float64) time.Duration {
	idx := int(p*float64(len(sorted))+0.999999) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

// Time runs fn, records it as one call of op with items items, and returns
// fn's error. The gopher-embed packages use it internally.
func Time(op string, items int, fn func() error) error {
	start := time.Now()
	err := fn()
	Default.Record(op, items, time.Since(start))
	return err
}

// Record adds one call to Default.
func Record(op string, items int, d time.Duration) { Default.Record(op, items, d) }

// Snapshot returns the figures of Default.
func Snapshot() Report { return Default.Snapshot() }

// Reset forgets all figures of Default.
func Reset() { Default.Reset() }

// Probe runs fn runs times with a fixed workload of items items and records
// each run under ProbePrefix+name. It returns the figures of these runs only.
// The first run is a warm-up and is not recorded, so model loading and page
// faults do not distort the result. It stops at the first error or when ctx
// is done.
func Probe(ctx context.Context, name string, items, runs int, fn func(context.Context) error) (OpStats, error) {
	if runs < 1 {
		runs = 1
	}
	rec := NewRecorder(runs)
	if err := fn(ctx); err != nil {
		return OpStats{}, err
	}
	for range runs {
		if err := ctx.Err(); err != nil {
			return OpStats{}, err
		}
		start := time.Now()
		if err := fn(ctx); err != nil {
			return OpStats{}, err
		}
		d := time.Since(start)
		rec.Record(name, items, d)
		Default.Record(ProbePrefix+name, items, d)
	}
	return rec.Snapshot().Ops[0], nil
}
