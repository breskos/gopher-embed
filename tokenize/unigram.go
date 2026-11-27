package tokenize

import (
	"encoding/json"
	"fmt"
	"math"
	"unicode/utf8"
)

// token is one model output: an ID and the normalized rune range it covers.
type token struct {
	id         int
	value      string
	start, end int // rune indices in the normalized piece
}

// model turns one pre-tokenized piece into tokens (TOK-013).
type model interface {
	tokenize(rs []rune) []token
	tokenToID(s string) (int, bool)
	idToToken(id int) (string, bool)
	vocabSize() int
}

// unigram is the SentencePiece Unigram model: the segmentation with the
// highest total log probability, found with the Viterbi algorithm.
type unigram struct {
	pieces   []string
	scores   []float64
	ids      map[string]int
	unkID    int
	unkScore float64
	maxLen   int // longest piece in runes
}

func parseUnigram(raw json.RawMessage) (*unigram, error) {
	var v struct {
		UnkID        *int                 `json:"unk_id"`
		Vocab        [][2]json.RawMessage `json:"vocab"`
		ByteFallback bool                 `json:"byte_fallback"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, fmt.Errorf("%w: Unigram: %v", ErrCorrupt, err)
	}
	if v.ByteFallback {
		return nil, fmt.Errorf("%w: Unigram byte_fallback", ErrUnsupported)
	}
	if v.UnkID == nil {
		return nil, fmt.Errorf("%w: Unigram without unk_id", ErrUnsupported)
	}
	if len(v.Vocab) == 0 {
		return nil, fmt.Errorf("%w: Unigram: empty vocabulary", ErrCorrupt)
	}
	u := &unigram{
		pieces: make([]string, len(v.Vocab)),
		scores: make([]float64, len(v.Vocab)),
		ids:    make(map[string]int, len(v.Vocab)),
		unkID:  *v.UnkID,
	}
	if u.unkID < 0 || u.unkID >= len(v.Vocab) {
		return nil, fmt.Errorf("%w: Unigram unk_id %d out of range", ErrCorrupt, u.unkID)
	}
	minScore := math.Inf(1)
	for i, e := range v.Vocab {
		if err := json.Unmarshal(e[0], &u.pieces[i]); err != nil {
			return nil, fmt.Errorf("%w: Unigram piece %d: %v", ErrCorrupt, i, err)
		}
		if err := json.Unmarshal(e[1], &u.scores[i]); err != nil {
			return nil, fmt.Errorf("%w: Unigram score %d: %v", ErrCorrupt, i, err)
		}
		if _, dup := u.ids[u.pieces[i]]; !dup {
			u.ids[u.pieces[i]] = i
		}
		minScore = min(minScore, u.scores[i])
		u.maxLen = max(u.maxLen, len([]rune(u.pieces[i])))
	}
	// tokenizers: unknown characters score min_score - 10 (kUnkPenalty).
	u.unkScore = minScore - 10
	return u, nil
}

func (u *unigram) tokenToID(s string) (int, bool) {
	id, ok := u.ids[s]
	return id, ok
}

func (u *unigram) idToToken(id int) (string, bool) {
	if id < 0 || id >= len(u.pieces) {
		return "", false
	}
	return u.pieces[id], true
}

func (u *unigram) vocabSize() int { return len(u.pieces) }

type viterbiNode struct {
	id      int
	start   int // -1: not reached
	score   float64
	reached bool
}

// tokenize finds the best segmentation. Candidate order and tie-breaking
// follow tokenizers' encode_optimized: start positions left to right,
// pieces from short to long, a later candidate wins only with a strictly
// higher score. Consecutive unknown characters are fused into one token.
func (u *unigram) tokenize(rs []rune) []token {
	n := len(rs)
	if n == 0 {
		return nil
	}
	best := make([]viterbiNode, n+1)
	best[0] = viterbiNode{reached: true, start: -1}
	// Look pieces up by their UTF-8 bytes: a map lookup with
	// string(bytes) does not allocate, string(runes) does.
	text := make([]byte, 0, n*2)
	at := make([]int, n+1) // byte offset of every rune
	for i, r := range rs {
		at[i] = len(text)
		text = utf8.AppendRune(text, r)
	}
	at[n] = len(text)
	for start := range n {
		here := best[start].score
		single := false
		limit := min(n, start+u.maxLen)
		for end := start + 1; end <= limit; end++ {
			id, ok := u.ids[string(text[at[start]:at[end]])]
			if !ok {
				continue
			}
			cand := u.scores[id] + here
			if t := &best[end]; !t.reached || cand > t.score {
				*t = viterbiNode{id: id, start: start, score: cand, reached: true}
			}
			if end == start+1 {
				single = true
			}
		}
		if !single {
			cand := u.unkScore + here
			if t := &best[start+1]; !t.reached || cand > t.score {
				*t = viterbiNode{id: u.unkID, start: start, score: cand, reached: true}
			}
		}
	}

	rev := make([]token, 0, n)
	for end := n; end > 0; {
		nd := best[end]
		rev = append(rev, token{id: nd.id, start: nd.start, end: end})
		end = nd.start
	}
	out := make([]token, 0, len(rev))
	for i := len(rev) - 1; i >= 0; i-- {
		t := rev[i]
		if t.id == u.unkID && len(out) > 0 && out[len(out)-1].id == u.unkID {
			out[len(out)-1].end = t.end
			continue
		}
		out = append(out, t)
	}
	for i := range out {
		if out[i].id == u.unkID {
			out[i].value = string(text[at[out[i].start]:at[out[i].end]])
		} else {
			out[i].value = u.pieces[out[i].id]
		}
	}
	return out
}
