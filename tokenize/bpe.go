package tokenize

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"strings"
)

// bpe is the byte-pair encoding model (TOK-014), a port of models::bpe in
// Hugging Face tokenizers: a word starts as single characters, and the
// merge with the lowest rank is applied until none is left. Dropout is not
// supported because it makes the result random (LP-2).
type bpe struct {
	vocab        map[string]int
	inverse      []string
	merges       map[[2]int]bpeMerge
	unk          string
	hasUnk       bool
	prefix       string // continuing_subword_prefix
	suffix       string // end_of_word_suffix
	fuseUnk      bool
	byteFallback bool
	ignoreMerges bool
}

type bpeMerge struct{ rank, id int }

func parseBPE(raw json.RawMessage) (*bpe, error) {
	var v struct {
		Dropout      *float64          `json:"dropout"`
		UnkToken     *string           `json:"unk_token"`
		Prefix       *string           `json:"continuing_subword_prefix"`
		Suffix       *string           `json:"end_of_word_suffix"`
		FuseUnk      bool              `json:"fuse_unk"`
		ByteFallback bool              `json:"byte_fallback"`
		IgnoreMerges bool              `json:"ignore_merges"`
		Vocab        map[string]int    `json:"vocab"`
		Merges       []json.RawMessage `json:"merges"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: BPE: %v", ErrCorrupt, err)
	}
	if v.Dropout != nil && *v.Dropout != 0 {
		return nil, fmt.Errorf("%w: BPE dropout %v (not deterministic)", ErrUnsupported, *v.Dropout)
	}
	b := &bpe{vocab: v.Vocab, merges: make(map[[2]int]bpeMerge, len(v.Merges)),
		fuseUnk: v.FuseUnk, byteFallback: v.ByteFallback, ignoreMerges: v.IgnoreMerges}
	if v.Prefix != nil {
		b.prefix = *v.Prefix
	}
	if v.Suffix != nil {
		b.suffix = *v.Suffix
	}
	b.inverse = make([]string, len(b.vocab))
	for tok, id := range b.vocab {
		if id < 0 || id >= len(b.inverse) || b.inverse[id] != "" {
			return nil, fmt.Errorf("%w: BPE ids are not 0..n-1", ErrCorrupt)
		}
		b.inverse[id] = tok
	}
	if v.UnkToken != nil {
		if _, ok := b.vocab[*v.UnkToken]; !ok {
			return nil, fmt.Errorf("%w: BPE unk_token %q not in vocabulary", ErrCorrupt, *v.UnkToken)
		}
		b.unk, b.hasUnk = *v.UnkToken, true
	}
	for rank, m := range v.Merges {
		l, r, err := parseMergePair(m)
		if err != nil {
			return nil, err
		}
		lid, ok1 := b.vocab[l]
		rid, ok2 := b.vocab[r]
		if !ok1 || !ok2 {
			return nil, fmt.Errorf("%w: BPE merge %q %q uses a token outside the vocabulary", ErrCorrupt, l, r)
		}
		// tokenizers cuts len(prefix) bytes from the right token, whether
		// it starts with the prefix or not.
		if len(r) < len(b.prefix) {
			return nil, fmt.Errorf("%w: BPE merge %q %q: right token shorter than the prefix", ErrCorrupt, l, r)
		}
		merged := l + r[len(b.prefix):]
		id, ok := b.vocab[merged]
		if !ok {
			return nil, fmt.Errorf("%w: BPE merge result %q not in vocabulary", ErrCorrupt, merged)
		}
		// A later duplicate overwrites an earlier one, as in tokenizers.
		b.merges[[2]int{lid, rid}] = bpeMerge{rank: rank, id: id}
	}
	return b, nil
}

// parseMergePair accepts both forms of tokenizer.json: "a b" (before
// tokenizers 0.20) and ["a", "b"].
func parseMergePair(raw json.RawMessage) (string, string, error) {
	var pair []string
	if err := json.Unmarshal(raw, &pair); err == nil {
		if len(pair) != 2 {
			return "", "", fmt.Errorf("%w: BPE merge %s", ErrCorrupt, raw)
		}
		return pair[0], pair[1], nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return "", "", fmt.Errorf("%w: BPE merge %s", ErrCorrupt, raw)
	}
	l, r, ok := strings.Cut(s, " ")
	if !ok || strings.Contains(r, " ") {
		return "", "", fmt.Errorf("%w: BPE merge %q", ErrCorrupt, s)
	}
	return l, r, nil
}

func (b *bpe) tokenToID(s string) (int, bool) {
	id, ok := b.vocab[s]
	return id, ok
}

func (b *bpe) idToToken(id int) (string, bool) {
	if id < 0 || id >= len(b.inverse) {
		return "", false
	}
	return b.inverse[id], true
}

func (b *bpe) vocabSize() int { return len(b.inverse) }

// bpeSymbol is one part of a word during merging: the rune range
// [start, end) of the piece it covers; prev/next link the parts that are
// still alive, prev = -2 marks a removed part.
type bpeSymbol struct {
	id         int
	prev, next int
	start, end int
}

func (b *bpe) tokenize(rs []rune) []token {
	if len(rs) == 0 {
		return nil
	}
	if b.ignoreMerges {
		if id, ok := b.vocab[string(rs)]; ok {
			return []token{{id: id, value: b.inverse[id], start: 0, end: len(rs)}}
		}
	}
	syms := b.initialSymbols(rs)
	b.mergeAll(syms)
	out := make([]token, 0, len(syms))
	for _, s := range syms {
		if s.prev == -2 {
			continue // removed by a merge
		}
		out = append(out, token{id: s.id, value: b.inverse[s.id], start: s.start, end: s.end})
	}
	return out
}

// initialSymbols follows BPE::merge_word: every rune becomes a symbol,
// with prefix and suffix applied for the lookup; unknown runes become byte
// tokens (byte_fallback) or the unknown token, fused if fuse_unk is set.
// Byte tokens of one rune all cover that rune, as the Python reference
// reports them.
func (b *bpe) initialSymbols(rs []rune) []bpeSymbol {
	syms := make([]bpeSymbol, 0, len(rs))
	add := func(id, start, end int) {
		syms = append(syms, bpeSymbol{id: id, start: start, end: end})
	}
	unkID, unkStart, unkEnd, pending := 0, 0, 0, false
	flushUnk := func() {
		if pending {
			add(unkID, unkStart, unkEnd)
			pending = false
		}
	}
	var sb strings.Builder
	for i, r := range rs {
		sb.Reset()
		if i > 0 {
			sb.WriteString(b.prefix)
		}
		sb.WriteRune(r)
		if i == len(rs)-1 {
			sb.WriteString(b.suffix)
		}
		s := sb.String()
		if id, ok := b.vocab[s]; ok {
			flushUnk()
			add(id, i, i+1)
			continue
		}
		if b.byteFallback {
			ids := make([]int, 0, len(s))
			for k := 0; k < len(s); k++ {
				id, ok := b.vocab[fmt.Sprintf("<0x%02X>", s[k])]
				if !ok {
					ids = nil
					break
				}
				ids = append(ids, id)
			}
			if ids != nil {
				// tokenizers does not flush a pending unknown token here
				// either; it is added before the next known rune or at
				// the end, so keep the same order.
				for _, id := range ids {
					add(id, i, i+1)
				}
				continue
			}
		}
		if !b.hasUnk {
			continue // tokenizers drops the rune
		}
		switch {
		case pending && b.fuseUnk:
			unkEnd = i + 1
		case pending:
			add(unkID, unkStart, unkEnd)
			unkStart, unkEnd = i, i+1
		default:
			unkID, unkStart, unkEnd, pending = b.vocab[b.unk], i, i+1, true
		}
	}
	flushUnk()
	for i := range syms {
		syms[i].prev = i - 1
		syms[i].next = i + 1
	}
	if len(syms) > 0 {
		syms[len(syms)-1].next = -1
	}
	return syms
}

type mergeItem struct{ pos, rank, id int }

type mergeQueue []mergeItem

func (q mergeQueue) Len() int { return len(q) }
func (q mergeQueue) Less(i, j int) bool {
	if q[i].rank != q[j].rank {
		return q[i].rank < q[j].rank
	}
	return q[i].pos < q[j].pos
}
func (q mergeQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *mergeQueue) Push(x any)   { *q = append(*q, x.(mergeItem)) }
func (q *mergeQueue) Pop() any {
	old := *q
	x := old[len(old)-1]
	*q = old[:len(old)-1]
	return x
}

// mergeAll is Word::merge_all: a priority queue ordered by rank, then
// position; stale entries are skipped. Removed symbols are marked with
// prev = -2.
func (b *bpe) mergeAll(syms []bpeSymbol) {
	q := make(mergeQueue, 0, len(syms))
	for i := 0; i+1 < len(syms); i++ {
		if m, ok := b.merges[[2]int{syms[i].id, syms[i+1].id}]; ok {
			q = append(q, mergeItem{pos: i, rank: m.rank, id: m.id})
		}
	}
	heap.Init(&q)
	for q.Len() > 0 {
		top := heap.Pop(&q).(mergeItem)
		cur := &syms[top.pos]
		if cur.prev == -2 || cur.next == -1 {
			continue
		}
		nextPos := cur.next
		right := syms[nextPos]
		if m, ok := b.merges[[2]int{cur.id, right.id}]; !ok || m.id != top.id {
			continue
		}
		cur.id = top.id
		cur.end = right.end
		cur.next = right.next
		syms[nextPos].prev = -2
		if right.next >= 0 {
			syms[right.next].prev = top.pos
		}
		if cur.prev >= 0 {
			if m, ok := b.merges[[2]int{syms[cur.prev].id, cur.id}]; ok {
				heap.Push(&q, mergeItem{pos: cur.prev, rank: m.rank, id: m.id})
			}
		}
		if cur.next >= 0 {
			if m, ok := b.merges[[2]int{cur.id, syms[cur.next].id}]; ok {
				heap.Push(&q, mergeItem{pos: top.pos, rank: m.rank, id: m.id})
			}
		}
	}
}
