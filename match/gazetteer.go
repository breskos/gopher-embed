package match

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"
)

// ErrInvalid reports an invalid entry, option or pattern.
var ErrInvalid = errors.New("match: invalid argument")

// Entry is a known name (MAT-001): a person, a place, a business or
// anything else.
type Entry struct {
	// ID identifies the entry; adding an entry with an existing ID
	// replaces it.
	ID string
	// Type is free to choose, such as "person", "place" or "business".
	Type string
	// Name is the main form ("Lea Brandt").
	Name string
	// Variants are further forms: nicknames, abbreviations, first or last
	// name alone ("Lea", "Brandt").
	Variants []string
}

// Candidate is one entry a match may refer to.
type Candidate struct {
	ID, Type string
	// Variant is the form of the entry that matched, as given in the
	// entry.
	Variant string
}

// Match is one occurrence of a known name in a text.
type Match struct {
	// Start and End are byte offsets, RuneStart and RuneEnd rune offsets
	// into the text; Text is text[Start:End].
	Start, End         int
	RuneStart, RuneEnd int
	Text               string
	// Candidates are all entries the text may refer to, the most specific
	// type first, then by ID (MAT-007). There is at least one; more than
	// one means the match is ambiguous and the caller decides.
	Candidates []Candidate
	// Distance is the number of edits between the text and the variant:
	// 0 for exact matches, more for fuzzy ones (MAT-011).
	Distance int
	// Phonetic is true if the match was found by sound (Kölner Phonetik,
	// MAT-012).
	Phonetic bool
}

// Ambiguous reports whether the match has more than one candidate.
func (m Match) Ambiguous() bool { return len(m.Candidates) > 1 }

// GazetteerOptions configure a Gazetteer. The zero value is usable.
type GazetteerOptions struct {
	// Language gives the inflection rules; nil means German.
	Language *Language
	// TypeOrder lists types from the most specific; it decides between
	// overlapping matches of the same length (MAT-006) and orders
	// candidates. Types not listed come after, by name.
	TypeOrder []string
	// Declined lists types whose names are declined like German place
	// names: the last word takes Language.DeclensionSuffixes, the others
	// swap Language.AdjectiveEndings ("Goldener Hirsch" → "im Goldenen
	// Hirschen"). Use it for places and businesses, not for persons.
	Declined []string
	// Fuzzy enables typo-tolerant matching (MAT-010) with MaxDistance.
	Fuzzy bool
	// MaxDistance returns how many edits a variant of the given length in
	// runes may have; nil means 0 up to 4 runes, 1 up to 8, else 2.
	MaxDistance func(runes int) int
	// Phonetic enables matching by sound with the Kölner Phonetik
	// (MAT-012) for variants that MaxDistance allows to have errors.
	Phonetic bool
}

// Gazetteer finds known names in texts (MAT-001 ff.). Find is safe for
// concurrent use, also while entries are added or removed (MAT-008).
type Gazetteer struct {
	opts     GazetteerOptions
	lang     *lang
	declined map[string]bool
	typeRank map[string]int
	maxDist  func(int) int

	mu      sync.Mutex // serializes changes
	entries map[string]Entry
	cur     atomic.Pointer[snapshot]
}

// snapshot is an immutable state of the gazetteer; changes build a new one
// and swap it in.
type snapshot struct {
	entries []Entry // sorted by ID
	pats    []pattern
	ac      *automaton
	fuzzy   *fuzzyTrie
	phon    map[string][]int32
	maxWord int // most words in a phonetic pattern
	// key orders entries as candidates: by type rank, then ID.
	key []int32
}

// pattern is one folded form, shared by all entries that have it.
type pattern struct {
	s     string
	runes int
	cands []patCand
	// startWord and endWord tell whether the pattern starts or ends with
	// a letter or digit, which then must not continue in the text.
	startWord, endWord bool
	// sxz is true if the pattern ends with s, x or z, which allows a bare
	// apostrophe suffix ("Jonas'").
	sxz bool
	// hasPlain and hasDeclined tell which suffix sets the candidates use.
	hasPlain, hasDeclined bool
	// best is the most specific type rank among the plain and the
	// declined candidates, noType if there are none.
	best [2]int32
}

type patCand struct {
	entry    int32
	variant  string
	declined bool
}

// NewGazetteer returns an empty gazetteer.
func NewGazetteer(opts GazetteerOptions) (*Gazetteer, error) {
	l, err := compileLanguage(opts.Language)
	if err != nil {
		return nil, err
	}
	g := &Gazetteer{
		opts:     opts,
		lang:     l,
		declined: map[string]bool{},
		typeRank: map[string]int{},
		maxDist:  opts.MaxDistance,
		entries:  map[string]Entry{},
	}
	if g.maxDist == nil {
		g.maxDist = DefaultMaxDistance
	}
	for _, t := range opts.Declined {
		g.declined[t] = true
	}
	for i, t := range opts.TypeOrder {
		if _, ok := g.typeRank[t]; !ok {
			g.typeRank[t] = i
		}
	}
	g.cur.Store(&snapshot{})
	return g, nil
}

// DefaultMaxDistance allows no error up to 4 runes, one up to 8 and two
// beyond (MAT-010).
func DefaultMaxDistance(runes int) int {
	switch {
	case runes <= 4:
		return 0
	case runes <= 8:
		return 1
	default:
		return 2
	}
}

// Add adds or replaces entries. Either all entries are added or, if one is
// invalid, none.
func (g *Gazetteer) Add(entries ...Entry) error {
	for _, e := range entries {
		if e.ID == "" {
			return fmt.Errorf("%w: entry without ID", ErrInvalid)
		}
		for _, v := range append([]string{e.Name}, e.Variants...) {
			if _, ok := foldString(v, foldNames); !ok {
				return fmt.Errorf("%w: entry %q has an empty form %q", ErrInvalid, e.ID, v)
			}
		}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, e := range entries {
		e.Variants = append([]string(nil), e.Variants...)
		g.entries[e.ID] = e
	}
	g.rebuild()
	return nil
}

// Remove removes the entries with the given IDs and returns how many
// existed.
func (g *Gazetteer) Remove(ids ...string) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	n := 0
	for _, id := range ids {
		if _, ok := g.entries[id]; ok {
			delete(g.entries, id)
			n++
		}
	}
	if n > 0 {
		g.rebuild()
	}
	return n
}

// Get returns the entry with the given ID.
func (g *Gazetteer) Get(id string) (Entry, bool) {
	s := g.cur.Load()
	i := sort.Search(len(s.entries), func(i int) bool { return s.entries[i].ID >= id })
	if i < len(s.entries) && s.entries[i].ID == id {
		e := s.entries[i]
		e.Variants = append([]string(nil), e.Variants...)
		return e, true
	}
	return Entry{}, false
}

// Len returns the number of entries.
func (g *Gazetteer) Len() int { return len(g.cur.Load().entries) }

// rebuild builds a new snapshot from g.entries; g.mu is held. Readers keep
// using the old snapshot until the new one is stored.
func (g *Gazetteer) rebuild() {
	s := &snapshot{entries: make([]Entry, 0, len(g.entries))}
	for _, e := range g.entries {
		s.entries = append(s.entries, e)
	}
	sort.Slice(s.entries, func(i, j int) bool { return s.entries[i].ID < s.entries[j].ID })

	index := map[string]int32{}
	add := func(form string, c patCand) {
		p, ok := index[form]
		if !ok {
			p = int32(len(s.pats))
			index[form] = p
			first, _ := utf8.DecodeRuneInString(form)
			last, _ := utf8.DecodeLastRuneInString(form)
			s.pats = append(s.pats, pattern{
				s: form, runes: utf8.RuneCountInString(form),
				startWord: isWordRune(first), endWord: isWordRune(last),
				sxz: last == 's' || last == 'x' || last == 'z',
			})
		}
		pat := &s.pats[p]
		for _, old := range pat.cands {
			if old.entry == c.entry && old.declined == c.declined {
				return // the same entry with another variant of the same form
			}
		}
		pat.cands = append(pat.cands, c)
		if c.declined {
			pat.hasDeclined = true
		} else {
			pat.hasPlain = true
		}
	}
	for i, e := range s.entries {
		declined := g.declined[e.Type]
		for _, v := range append([]string{e.Name}, e.Variants...) {
			form, _ := foldString(v, foldNames)
			c := patCand{entry: int32(i), variant: v, declined: declined}
			add(form, c)
			if declined {
				for _, alt := range g.adjectiveForms(form) {
					add(alt, c)
				}
			}
		}
	}
	// Candidate order: type rank, then ID (entries are sorted by ID).
	byType := make([]int32, len(s.entries))
	for i := range byType {
		byType[i] = int32(i)
	}
	slices.SortStableFunc(byType, func(a, b int32) int {
		return g.compareType(s.entries[a].Type, s.entries[b].Type)
	})
	s.key = make([]int32, len(s.entries))
	typeRank := make([]int32, len(s.entries))
	rank := int32(0)
	for k, e := range byType {
		if k > 0 && s.entries[e].Type != s.entries[byType[k-1]].Type {
			rank++
		}
		s.key[e] = int32(k)
		typeRank[e] = rank
	}
	forms := make([]string, len(s.pats))
	for i := range s.pats {
		p := &s.pats[i]
		forms[i] = p.s
		slices.SortStableFunc(p.cands, func(a, b patCand) int { return cmp.Compare(s.key[a.entry], s.key[b.entry]) })
		p.best = [2]int32{noType, noType}
		for _, c := range p.cands {
			f := 0
			if c.declined {
				f = 1
			}
			p.best[f] = min(p.best[f], typeRank[c.entry])
		}
	}
	s.ac = buildAutomaton(forms)
	if g.opts.Fuzzy {
		s.fuzzy = buildFuzzyTrie(s.pats, g.maxDist)
	}
	if g.opts.Phonetic {
		s.phon = map[string][]int32{}
		for i, p := range s.pats {
			if g.maxDist(p.runes) == 0 {
				continue
			}
			code, words := phoneticKey(p.s)
			if code == "" {
				continue
			}
			s.phon[code] = append(s.phon[code], int32(i))
			if words > s.maxWord {
				s.maxWord = words
			}
		}
	}
	g.cur.Store(s)
}

// maxAdjectiveForms limits the forms generated for one declined name.
const maxAdjectiveForms = 64

// adjectiveForms returns the other declined forms of a folded multi-word
// name: every word but the last that ends in an adjective ending takes
// each of the other endings.
func (g *Gazetteer) adjectiveForms(form string) []string {
	words := strings.Split(form, " ")
	if len(words) < 2 || len(g.lang.adjEndings) == 0 {
		return nil
	}
	alts := make([][]string, len(words))
	total := 1
	for i, w := range words {
		alts[i] = []string{w}
		if i == len(words)-1 {
			continue
		}
		stem, ok := "", false
		for _, e := range g.lang.adjEndings {
			// The longest ending wins: "goldenen" has stem "golden".
			if strings.HasSuffix(w, e) && utf8.RuneCountInString(w)-utf8.RuneCountInString(e) >= 3 &&
				(!ok || len(e) > len(w)-len(stem)) {
				stem, ok = w[:len(w)-len(e)], true
			}
		}
		if !ok {
			continue
		}
		for _, e := range g.lang.adjEndings {
			if stem+e != w {
				alts[i] = append(alts[i], stem+e)
			}
		}
		total *= len(alts[i])
		if total > maxAdjectiveForms {
			return nil
		}
	}
	var out []string
	var walk func(i int, prefix []string)
	walk = func(i int, prefix []string) {
		if i == len(words) {
			if s := strings.Join(prefix, " "); s != form {
				out = append(out, s)
			}
			return
		}
		for _, a := range alts[i] {
			walk(i+1, append(prefix, a))
		}
	}
	walk(0, make([]string, 0, len(words)))
	return out
}

// hit is a raw occurrence before overlaps are resolved; start and end are
// offsets into the folded text.
type hit struct {
	start, end int
	suffix     int
	pat        int32
	declined   bool // which candidates: those with this declined flag
	allCands   bool // fuzzy and phonetic hits take all candidates
	dist       int
	phon       bool
}

type findScratch struct {
	f      folded
	hits   []hit
	rs     []rune
	ro     []int
	rows   [][]int32
	groups []group
	order  []int32
	keep   []int32
	taken  [][2]int
	refs   []*patCand
}

var scratchPool = sync.Pool{New: func() any { return new(findScratch) }}

// Find returns the known names in text, ordered by position (MAT-002).
// Overlapping occurrences are resolved: the longest wins, then the exact
// one, then the one without inflection, then the most specific type, then
// the first (MAT-006).
func (g *Gazetteer) Find(text string) []Match {
	s := g.cur.Load()
	if len(s.pats) == 0 || text == "" {
		return nil
	}
	sc := scratchPool.Get().(*findScratch)
	defer scratchPool.Put(sc)
	fold(&sc.f, text, foldNames)
	b := sc.f.b
	hits := sc.hits[:0]
	s.ac.scan(b, func(p int32, end int) {
		pat := &s.pats[p]
		start := end - len(pat.s)
		if pat.startWord && wordBefore(b, start) {
			return
		}
		if pat.hasPlain {
			if e, suf, ok := g.wordEnd(b, end, pat, false); ok {
				hits = append(hits, hit{start: start, end: e, suffix: suf, pat: p})
			}
		}
		if pat.hasDeclined {
			if e, suf, ok := g.wordEnd(b, end, pat, true); ok {
				hits = append(hits, hit{start: start, end: e, suffix: suf, pat: p, declined: true})
			}
		}
	})
	if s.fuzzy != nil || s.phon != nil {
		sc.rs, sc.ro = sc.rs[:0], sc.ro[:0]
		for i := 0; i < len(b); {
			r, size := utf8.DecodeRune(b[i:])
			sc.rs = append(sc.rs, r)
			sc.ro = append(sc.ro, i)
			i += size
		}
		sc.ro = append(sc.ro, len(b))
		if s.fuzzy != nil {
			hits = g.fuzzyHits(s, sc, hits)
		}
		if s.phon != nil {
			hits = g.phoneticHits(s, sc, hits)
		}
	}
	sc.hits = hits
	return g.resolve(s, text, sc)
}

// wordEnd checks the end of an occurrence that ends at end: a suffix may
// follow (MAT-005), and then the word must end (MAT-003).
func (g *Gazetteer) wordEnd(b []byte, end int, pat *pattern, declined bool) (int, int, bool) {
	if !pat.endWord {
		return end, 0, true
	}
	best := -1
	try := func(sufs []string) {
		for _, suf := range sufs {
			if len(suf) <= best || !hasPrefixAt(b, end, suf) {
				continue
			}
			if strings.Trim(suf, "'") == "" && !pat.sxz {
				continue
			}
			if wordAt(b, end+len(suf)) {
				continue
			}
			best = len(suf)
		}
	}
	try(g.lang.suffixes)
	if declined {
		try(g.lang.declSuffixes)
	}
	if best > 0 {
		return end + best, best, true
	}
	if wordAt(b, end) {
		return 0, 0, false
	}
	return end, 0, true
}

func hasPrefixAt(b []byte, i int, s string) bool {
	return len(b)-i >= len(s) && string(b[i:i+len(s)]) == s
}

// resolve merges hits with the same span, resolves overlaps and maps the
// result back to the original text. Candidate lists are only built for
// the matches that are kept.
func (g *Gazetteer) resolve(s *snapshot, text string, sc *findScratch) []Match {
	hits := sc.hits
	if len(hits) == 0 {
		return nil
	}
	slices.SortFunc(hits, func(a, b hit) int {
		return cmp.Or(cmp.Compare(a.start, b.start), cmp.Compare(a.end, b.end), cmp.Compare(a.dist, b.dist),
			cmpBool(a.phon, b.phon), cmp.Compare(a.suffix, b.suffix), cmp.Compare(a.pat, b.pat))
	})
	groups := sc.groups[:0]
	for i := 0; i < len(hits); {
		h := &hits[i]
		gr := group{lo: i, best: noType}
		j := i
		for ; j < len(hits) && hits[j].start == h.start && hits[j].end == h.end && hits[j].dist == h.dist &&
			hits[j].phon == h.phon && hits[j].suffix == h.suffix; j++ {
			gr.best = min(gr.best, s.pats[hits[j].pat].bestType(&hits[j]))
		}
		gr.hi = j
		i = j
		if gr.best != noType {
			groups = append(groups, gr)
		}
	}
	sc.groups = groups
	order := sc.order[:0]
	for i := range groups {
		order = append(order, int32(i))
	}
	sc.order = order
	slices.SortStableFunc(order, func(x, y int32) int {
		a, b := &groups[x], &groups[y]
		ha, hb := &hits[a.lo], &hits[b.lo]
		return cmp.Or(cmp.Compare(hb.end-hb.start, ha.end-ha.start), cmp.Compare(ha.dist, hb.dist),
			cmpBool(ha.phon, hb.phon), cmp.Compare(ha.suffix, hb.suffix), cmp.Compare(a.best, b.best),
			cmp.Compare(ha.start, hb.start))
	})
	// Accepted spans, sorted by start and never overlapping.
	taken := sc.taken[:0]
	keep := sc.keep[:0]
	for _, gi := range order {
		h := &hits[groups[gi].lo]
		k := sort.Search(len(taken), func(k int) bool { return taken[k][0] >= h.end })
		if k > 0 && taken[k-1][1] > h.start {
			continue
		}
		taken = slices.Insert(taken, k, [2]int{h.start, h.end})
		keep = append(keep, gi)
	}
	sc.taken, sc.keep = taken, keep
	slices.Sort(keep)
	out := make([]Match, 0, len(keep))
	rc := runeCounter{text: text}
	f := &sc.f
	for _, gi := range keep {
		gr := &groups[gi]
		h := &hits[gr.lo]
		from, to := int(f.from[h.start]), int(f.to[h.end-1])
		m := Match{Start: from, End: to, Text: text[from:to], Distance: h.dist, Phonetic: h.phon}
		m.Candidates = s.candidates(hits[gr.lo:gr.hi], sc)
		m.RuneStart = rc.at(from)
		m.RuneEnd = rc.at(to)
		out = append(out, m)
	}
	return out
}

// group is a run of hits with the same span; best is the most specific
// type among their candidates.
type group struct {
	lo, hi int
	best   int32
}

const noType = int32(1<<31 - 1)

func cmpBool(a, b bool) int {
	switch {
	case a == b:
		return 0
	case !a:
		return -1
	}
	return 1
}

// takes reports whether candidate c belongs to hit h: fuzzy and phonetic
// hits take all candidates, the others those with matching suffixes.
func (h *hit) takes(c *patCand) bool { return h.allCands || c.declined == h.declined }

// bestType returns the most specific type rank among the candidates of h.
func (p *pattern) bestType(h *hit) int32 {
	switch {
	case h.allCands:
		return min(p.best[0], p.best[1])
	case h.declined:
		return p.best[1]
	}
	return p.best[0]
}

// candidates builds the candidate list of a group of hits, ordered by
// type rank and ID, each entry once.
func (s *snapshot) candidates(hits []hit, sc *findScratch) []Candidate {
	refs := sc.refs[:0]
	for i := range hits {
		h := &hits[i]
		cands := s.pats[h.pat].cands
		for k := range cands {
			if h.takes(&cands[k]) {
				refs = append(refs, &cands[k])
			}
		}
	}
	if len(hits) > 1 {
		// Pattern candidates are sorted already; only merged groups need
		// sorting and de-duplication.
		slices.SortStableFunc(refs, func(a, b *patCand) int { return cmp.Compare(s.key[a.entry], s.key[b.entry]) })
		refs = slices.CompactFunc(refs, func(a, b *patCand) bool { return a.entry == b.entry })
	}
	out := make([]Candidate, len(refs))
	for i, c := range refs {
		e := &s.entries[c.entry]
		out[i] = Candidate{ID: e.ID, Type: e.Type, Variant: c.variant}
	}
	clear(refs)
	sc.refs = refs[:0]
	return out
}

// compareType orders types by TypeOrder, then by name.
func (g *Gazetteer) compareType(a, b string) int {
	ra, oka := g.typeRank[a]
	rb, okb := g.typeRank[b]
	switch {
	case oka && okb && ra != rb:
		if ra < rb {
			return -1
		}
		return 1
	case oka && !okb:
		return -1
	case !oka && okb:
		return 1
	}
	return strings.Compare(a, b)
}
