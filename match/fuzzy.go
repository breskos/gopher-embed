package match

import (
	"sort"
	"unicode/utf8"
)

// Distance returns the Damerau-Levenshtein distance between a and b in
// runes (optimal string alignment: insertions, deletions, substitutions
// and transpositions of neighbours each count 1). It compares the strings
// as given; fold them first to ignore case and umlaut spelling.
func Distance(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev2 := make([]int, len(rb)+1)
	prev := make([]int, len(rb)+1)
	cur := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur[0] = i
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			v := min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
			if i > 1 && j > 1 && ra[i-1] == rb[j-2] && ra[i-2] == rb[j-1] {
				v = min(v, prev2[j-2]+1)
			}
			cur[j] = v
		}
		prev2, prev, cur = prev, cur, prev2
	}
	return prev[len(rb)]
}

// fuzzyTrie holds the patterns that may have errors as a trie of runes,
// searched with one row of the distance table per trie level (MAT-010).
type fuzzyTrie struct {
	nodes  []ftNode
	kids   []ftKid
	maxLen int
	maxErr int
}

type ftNode struct {
	kidStart, kidEnd int32
	pat              int32 // pattern ending here, or -1
	// maxErr is the largest number of errors a pattern below may have.
	maxErr int32
}

type ftKid struct {
	r rune
	n int32
}

func buildFuzzyTrie(pats []pattern, maxDist func(int) int) *fuzzyTrie {
	type bnode struct {
		kids   map[rune]int32
		pat    int32
		maxErr int32
	}
	nodes := []bnode{{kids: map[rune]int32{}, pat: -1}}
	t := &fuzzyTrie{}
	for p, pat := range pats {
		e := maxDist(pat.runes)
		if e <= 0 || !pat.startWord {
			continue
		}
		path := []int32{0}
		cur := int32(0)
		for _, r := range pat.s {
			nx, ok := nodes[cur].kids[r]
			if !ok {
				nx = int32(len(nodes))
				nodes = append(nodes, bnode{kids: map[rune]int32{}, pat: -1})
				nodes[cur].kids[r] = nx
			}
			cur = nx
			path = append(path, cur)
		}
		nodes[cur].pat = int32(p)
		for _, n := range path {
			nodes[n].maxErr = max(nodes[n].maxErr, int32(e))
		}
		t.maxLen = max(t.maxLen, pat.runes)
		t.maxErr = max(t.maxErr, e)
	}
	t.nodes = make([]ftNode, len(nodes))
	for i, n := range nodes {
		rs := make([]rune, 0, len(n.kids))
		for r := range n.kids {
			rs = append(rs, r)
		}
		sort.Slice(rs, func(a, b int) bool { return rs[a] < rs[b] })
		t.nodes[i] = ftNode{kidStart: int32(len(t.kids)), pat: n.pat, maxErr: n.maxErr}
		for _, r := range rs {
			t.kids = append(t.kids, ftKid{r, n.kids[r]})
		}
		t.nodes[i].kidEnd = int32(len(t.kids))
	}
	return t
}

// fuzzyHits adds hits within the allowed distance that start at the start
// of a word and end at the end of one.
func (g *Gazetteer) fuzzyHits(s *snapshot, sc *findScratch, hits []hit) []hit {
	t := s.fuzzy
	if t.maxErr == 0 {
		return hits
	}
	rs := sc.rs
	for len(sc.rows) < t.maxLen+1 {
		sc.rows = append(sc.rows, nil)
	}
	for st := 0; st < len(rs); st++ {
		if !isWordRune(rs[st]) || (st > 0 && isWordRune(rs[st-1])) {
			continue
		}
		w := rs[st:min(len(rs), st+t.maxLen+t.maxErr)]
		for d := range sc.rows {
			if cap(sc.rows[d]) < len(w)+1 {
				sc.rows[d] = make([]int32, len(w)+1, t.maxLen+t.maxErr+1)
			}
			sc.rows[d] = sc.rows[d][:len(w)+1]
		}
		row0 := sc.rows[0]
		for j := range row0 {
			row0[j] = int32(min(j, t.maxErr+1))
		}
		search := fuzzySearch{t: t, g: g, w: w, rows: sc.rows, ends: func(j int) bool {
			return st+j == len(rs) || !isWordRune(rs[st+j])
		}}
		search.visit = func(pat int32, j, d int) {
			hits = append(hits, hit{start: sc.ro[st], end: sc.ro[st+j], pat: pat, allCands: true, dist: d})
		}
		search.walk(0, 0, 0)
	}
	return hits
}

type fuzzySearch struct {
	t     *fuzzyTrie
	g     *Gazetteer
	w     []rune
	rows  [][]int32
	ends  func(j int) bool
	visit func(pat int32, j, d int)
}

// walk extends the distance table below node n at depth d; prev is the
// rune on the edge into n. Only a band around the diagonal is computed:
// cells further out exceed the largest allowed distance anyway.
func (f *fuzzySearch) walk(n int32, d int, prev rune) {
	nd := &f.t.nodes[n]
	w := f.w
	e := f.t.maxErr
	inf := int32(e + 1)
	lo, hi := max(1, d+1-e), min(len(w), d+1+e)
	for _, k := range f.t.kids[nd.kidStart:nd.kidEnd] {
		child := &f.t.nodes[k.n]
		above, row := f.rows[d], f.rows[d+1]
		row[0] = int32(d + 1)
		best := row[0]
		if lo-1 >= 1 {
			row[lo-1] = inf
		}
		for j := lo; j <= hi; j++ {
			cost := int32(1)
			if w[j-1] == k.r {
				cost = 0
			}
			v := min(above[j]+1, row[j-1]+1, above[j-1]+cost)
			if d >= 1 && j > 1 && w[j-1] == prev && w[j-2] == k.r {
				v = min(v, f.rows[d-1][j-2]+1)
			}
			row[j] = v
			best = min(best, v)
		}
		if hi+1 <= len(w) {
			row[hi+1] = inf
		}
		if best > child.maxErr {
			continue
		}
		if child.pat >= 0 {
			f.report(child.pat, d+1, row, lo, hi)
		}
		f.walk(k.n, d+1, k.r)
	}
}

// report finds the best end in the text for a pattern of length n runes:
// the smallest distance within its limit that ends a word, the length
// closest to n on ties. Exact occurrences are left to the automaton.
func (f *fuzzySearch) report(pat int32, n int, row []int32, lo, hi int) {
	limit := int32(f.g.maxDist(n))
	bestJ, bestD := -1, limit+1
	for j := lo; j <= hi; j++ {
		v := row[j]
		if v > limit || !f.ends(j) {
			continue
		}
		if v < bestD || (v == bestD && abs(j-n) < abs(bestJ-n)) {
			bestJ, bestD = j, v
		}
	}
	if bestJ > 0 && bestD > 0 {
		f.visit(pat, bestJ, int(bestD))
	}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// phoneticHits adds hits whose words sound like a pattern (MAT-012).
func (g *Gazetteer) phoneticHits(s *snapshot, sc *findScratch, hits []hit) []hit {
	b := sc.f.b
	// Words of the folded text: [start, end) byte offsets, and whether
	// the word is joined to the next by exactly one space.
	type word struct {
		start, end int
		joined     bool
	}
	var words []word
	for i := 0; i < len(b); {
		r, size := utf8.DecodeRune(b[i:])
		if !isWordRune(r) {
			i += size
			continue
		}
		j := i + size
		for j < len(b) {
			r2, s2 := utf8.DecodeRune(b[j:])
			if !isWordRune(r2) {
				break
			}
			j += s2
		}
		words = append(words, word{start: i, end: j})
		i = j
	}
	for k := 0; k+1 < len(words); k++ {
		words[k].joined = words[k+1].start == words[k].end+1 && b[words[k].end] == ' '
	}
	codes := make([]string, len(words))
	for k, w := range words {
		codes[k] = ColognePhonetic(string(b[w.start:w.end]))
	}
	for k := range words {
		key := ""
		for n := 1; n <= s.maxWord && k+n <= len(words); n++ {
			if n > 1 {
				if !words[k+n-2].joined {
					break
				}
				key += " "
			}
			key += codes[k+n-1]
			if codes[k+n-1] == "" {
				break
			}
			start, end := words[k].start, words[k+n-1].end
			for _, p := range s.phon[key] {
				pat := &s.pats[p]
				// Sound alone is too loose for short words ("ins" and
				// "Jonas" share a code): the length may differ by one rune
				// per word, and at most half of the runes may differ.
				window := string(b[start:end])
				d := Distance(window, pat.s)
				if d == 0 || abs(utf8.RuneCountInString(window)-pat.runes) > n || 2*d > pat.runes {
					continue
				}
				hits = append(hits, hit{start: start, end: end, pat: p, allCands: true, dist: d, phon: true})
			}
		}
	}
	return hits
}

// phoneticKey returns the codes of the words of a folded pattern, joined
// by spaces, and the number of words; "" if a word has no code.
func phoneticKey(form string) (string, int) {
	key, n := "", 0
	for i := 0; i < len(form); {
		r, size := utf8.DecodeRuneInString(form[i:])
		if !isWordRune(r) {
			i += size
			continue
		}
		j := i + size
		for j < len(form) {
			r2, s2 := utf8.DecodeRuneInString(form[j:])
			if !isWordRune(r2) {
				break
			}
			j += s2
		}
		c := ColognePhonetic(form[i:j])
		if c == "" {
			return "", 0
		}
		if n > 0 {
			key += " "
		}
		key += c
		n++
		i = j
	}
	return key, n
}
