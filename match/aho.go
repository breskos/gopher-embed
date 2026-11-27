package match

import "sort"

// automaton is an Aho-Corasick automaton over the bytes of folded
// patterns (MAT-002). It is immutable after building and safe for
// concurrent use.
type automaton struct {
	root  [256]int32 // transitions of the root; 0 means back to the root
	nodes []acNode
	edges []acEdge
	// outs holds the patterns that end at each node, see acNode.out.
	outs []int32
}

type acNode struct {
	edgeStart, edgeEnd int32 // sorted transitions in edges
	fail               int32
	// out and outEnd delimit the patterns ending here in outs; dict is
	// the nearest node on the fail chain that has patterns, or -1.
	out, outEnd int32
	dict        int32
}

type acEdge struct {
	b    byte
	next int32
}

// buildAutomaton builds the automaton for pats; a match reports the
// pattern index.
func buildAutomaton(pats []string) *automaton {
	type buildNode struct {
		next map[byte]int32
		out  []int32
	}
	nodes := []buildNode{{next: map[byte]int32{}}}
	for p, s := range pats {
		cur := int32(0)
		for i := 0; i < len(s); i++ {
			nx, ok := nodes[cur].next[s[i]]
			if !ok {
				nx = int32(len(nodes))
				nodes = append(nodes, buildNode{next: map[byte]int32{}})
				nodes[cur].next[s[i]] = nx
			}
			cur = nx
		}
		nodes[cur].out = append(nodes[cur].out, int32(p))
	}

	a := &automaton{nodes: make([]acNode, len(nodes))}
	for i, n := range nodes {
		keys := make([]int, 0, len(n.next))
		for b := range n.next {
			keys = append(keys, int(b))
		}
		sort.Ints(keys)
		a.nodes[i].edgeStart = int32(len(a.edges))
		for _, b := range keys {
			a.edges = append(a.edges, acEdge{byte(b), n.next[byte(b)]})
		}
		a.nodes[i].edgeEnd = int32(len(a.edges))
		a.nodes[i].out = int32(len(a.outs))
		a.outs = append(a.outs, n.out...)
		a.nodes[i].outEnd = int32(len(a.outs))
		a.nodes[i].dict = -1
	}
	for _, e := range a.edges[a.nodes[0].edgeStart:a.nodes[0].edgeEnd] {
		a.root[e.b] = e.next
	}

	// Breadth-first: fail links and dictionary links.
	queue := make([]int32, 0, len(nodes))
	for _, e := range a.edges[a.nodes[0].edgeStart:a.nodes[0].edgeEnd] {
		queue = append(queue, e.next)
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, e := range a.edges[a.nodes[u].edgeStart:a.nodes[u].edgeEnd] {
			v := e.next
			f := a.step(a.nodes[u].fail, e.b)
			a.nodes[v].fail = f
			if a.nodes[f].outEnd > a.nodes[f].out {
				a.nodes[v].dict = f
			} else {
				a.nodes[v].dict = a.nodes[f].dict
			}
			queue = append(queue, v)
		}
	}
	return a
}

// child returns the transition of node n on b, or -1.
func (a *automaton) child(n int32, b byte) int32 {
	if n == 0 {
		if c := a.root[b]; c != 0 {
			return c
		}
		return -1
	}
	es := a.edges[a.nodes[n].edgeStart:a.nodes[n].edgeEnd]
	lo, hi := 0, len(es)
	for lo < hi {
		m := (lo + hi) / 2
		switch {
		case es[m].b == b:
			return es[m].next
		case es[m].b < b:
			lo = m + 1
		default:
			hi = m
		}
	}
	return -1
}

// step follows fail links from n until a transition on b exists.
func (a *automaton) step(n int32, b byte) int32 {
	for {
		if c := a.child(n, b); c >= 0 {
			return c
		}
		if n == 0 {
			return 0
		}
		n = a.nodes[n].fail
	}
}

// scan calls hit(pattern, end) for every occurrence of every pattern in b,
// end being the byte offset after the occurrence.
func (a *automaton) scan(b []byte, hit func(pat int32, end int)) {
	n := int32(0)
	for i := 0; i < len(b); i++ {
		n = a.step(n, b[i])
		for o := n; o > 0; o = a.nodes[o].dict {
			nd := &a.nodes[o]
			for _, p := range a.outs[nd.out:nd.outEnd] {
				hit(p, i+1)
			}
		}
	}
}
