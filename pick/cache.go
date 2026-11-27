package pick

import (
	"container/list"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/breskos/gopher-embed/vec"
)

// CacheOptions configure a semantic cache (SEL-030, SEL-031).
type CacheOptions struct {
	// Threshold is the minimum cosine similarity for a hit. It depends on
	// the model (ADR-009).
	Threshold float64
	// MaxEntries bounds the number of entries; the least recently used one
	// is evicted. 0 means 1000.
	MaxEntries int
	// MaxAge drops entries older than this, measured in the time passed to
	// Get and Put (simulation time). 0 means no limit.
	MaxAge time.Duration
}

// Cache returns an earlier result for a similar request (SEL-030), for
// example the answer of an LLM call. Requests only match within the same
// scope, built from key metadata such as character and task (see Scope).
// It is safe for concurrent use.
type Cache[V any] struct {
	mu    sync.Mutex
	opts  CacheOptions
	lru   *list.List // of *cacheEntry, most recently used first
	stats CacheStats
}

type cacheEntry[V any] struct {
	scope  string
	vector []float32
	value  V
	at     time.Time
	cost   float64
}

// CacheStats are the counters of a cache (SEL-033).
type CacheStats struct {
	Hits, Misses, Evictions, Expired int
	Entries                          int
	// Saved is the sum of the costs of all hits, e.g. LLM tokens or calls
	// that were not needed.
	Saved float64
}

// HitRate returns Hits / (Hits + Misses), 0 without requests.
func (s CacheStats) HitRate() float64 {
	if s.Hits+s.Misses == 0 {
		return 0
	}
	return float64(s.Hits) / float64(s.Hits+s.Misses)
}

// NewCache creates an empty cache.
func NewCache[V any](opts CacheOptions) (*Cache[V], error) {
	if opts.Threshold < -1 || opts.Threshold > 1 {
		return nil, fmt.Errorf("%w: threshold %v outside [-1, 1]", ErrInvalid, opts.Threshold)
	}
	if opts.MaxEntries < 0 || opts.MaxAge < 0 {
		return nil, fmt.Errorf("%w: negative limit", ErrInvalid)
	}
	if opts.MaxEntries == 0 {
		opts.MaxEntries = 1000
	}
	return &Cache[V]{opts: opts, lru: list.New()}, nil
}

// Scope builds a canonical scope from key metadata, independent of map
// order, e.g. Scope(map[string]string{"figure": "lea", "task": "dialog"}).
func Scope(keys map[string]string) string {
	names := make([]string, 0, len(keys))
	for k := range keys {
		names = append(names, k)
	}
	sort.Strings(names)
	var b strings.Builder
	for _, k := range names {
		fmt.Fprintf(&b, "%d:%s=%d:%s;", len(k), k, len(keys[k]), keys[k])
	}
	return b.String()
}

// Hit is a cache hit with its similarity, so the caller can decide whether
// it is close enough (SEL-032).
type Hit[V any] struct {
	Value      V
	Similarity float64
	// Age is now minus the time the value was stored.
	Age time.Duration
}

// Get returns the most similar stored value in the scope whose similarity
// reaches the threshold and that has not expired at now. Equal
// similarities prefer the more recently used entry.
func (c *Cache[V]) Get(scope string, vector []float32, now time.Time) (Hit[V], bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var best *list.Element
	bestSim := 0.0
	for e := c.lru.Front(); e != nil; {
		next := e.Next()
		ce := e.Value.(*cacheEntry[V])
		if c.expired(ce, now) {
			c.lru.Remove(e)
			c.stats.Expired++
			e = next
			continue
		}
		if ce.scope == scope && len(ce.vector) == len(vector) {
			s := float64(vec.Cosine(vector, ce.vector))
			if s >= c.opts.Threshold && (best == nil || s > bestSim) {
				best, bestSim = e, s
			}
		}
		e = next
	}
	if best == nil {
		c.stats.Misses++
		return Hit[V]{}, false
	}
	ce := best.Value.(*cacheEntry[V])
	c.lru.MoveToFront(best)
	c.stats.Hits++
	c.stats.Saved += ce.cost
	return Hit[V]{Value: ce.value, Similarity: bestSim, Age: now.Sub(ce.at)}, true
}

func (c *Cache[V]) expired(ce *cacheEntry[V], now time.Time) bool {
	return c.opts.MaxAge > 0 && now.Sub(ce.at) > c.opts.MaxAge
}

// Put stores a value for a request. cost is what a later hit saves (for
// Stats.Saved), e.g. the tokens of the LLM call. The vector is copied.
func (c *Cache[V]) Put(scope string, vector []float32, value V, now time.Time, cost float64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.lru.PushFront(&cacheEntry[V]{scope: scope, vector: append([]float32(nil), vector...), value: value, at: now, cost: cost})
	for c.lru.Len() > c.opts.MaxEntries {
		c.lru.Remove(c.lru.Back())
		c.stats.Evictions++
	}
}

// Stats returns the counters (SEL-033).
func (c *Cache[V]) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.stats
	s.Entries = c.lru.Len()
	return s
}

// Clear removes all entries; the counters stay.
func (c *Cache[V]) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.lru.Init()
}
