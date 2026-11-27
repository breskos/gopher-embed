package pick

import (
	"fmt"
	"sort"
)

// TokenCounter counts the tokens of a text in the target LLM. It is passed
// in because the LLM's tokenizer differs from the encoder's (SEL-020).
type TokenCounter func(string) int

// Order is the order of the selected candidates in the output (SEL-022).
type Order int

const (
	// ByScore lists the highest score first (ties by ID).
	ByScore Order = iota
	// Chronological lists the oldest first by OrderTimeField (ties by
	// ID); candidates without a time come first.
	Chronological
)

// Pot is one part of the prompt with its own token budget, e.g. 300 tokens
// for memories and 150 for facts (SEL-021).
type Pot struct {
	Name       string
	Budget     int
	Candidates []Scored // in the order they should be considered, usually by score
}

// BudgetOptions configure Fill.
type BudgetOptions struct {
	Count TokenCounter
	// CarryOver passes budget left in one pot to the others, in pot order
	// (SEL-021).
	CarryOver bool
	Order     Order
	// OrderTimeField is the metadata time field for Chronological.
	OrderTimeField string
}

// PotResult is the selection of one pot.
type PotResult struct {
	Name     string
	Selected []Scored
	// Used is the number of tokens of the selected texts; Budget is the
	// pot's own budget plus what it received from other pots.
	Used, Budget int
}

// Fill selects candidates for every pot under its token budget (SEL-020,
// SEL-021). Each pot takes its candidates in the given order and skips one
// that does not fit, continuing with the next, so smaller items can still
// use the rest of the budget. With CarryOver, the budget left after the
// first round is offered to the pots again in pot order. A candidate ID is
// selected at most once per pot.
func Fill(pots []Pot, opts BudgetOptions) ([]PotResult, error) {
	if opts.Count == nil {
		return nil, fmt.Errorf("%w: BudgetOptions.Count is required", ErrInvalid)
	}
	if opts.Order == Chronological && opts.OrderTimeField == "" {
		return nil, fmt.Errorf("%w: Chronological needs OrderTimeField", ErrInvalid)
	}
	res := make([]PotResult, len(pots))
	taken := make([][]bool, len(pots))
	cost := make([][]int, len(pots))
	for p, pot := range pots {
		if pot.Budget < 0 {
			return nil, fmt.Errorf("%w: pot %q has a negative budget", ErrInvalid, pot.Name)
		}
		res[p] = PotResult{Name: pot.Name, Budget: pot.Budget}
		taken[p] = make([]bool, len(pot.Candidates))
		cost[p] = make([]int, len(pot.Candidates))
		for i, c := range pot.Candidates {
			cost[p][i] = max(0, opts.Count(c.Text))
		}
	}
	fill := func(p int, budget int) int {
		seen := map[string]bool{}
		for _, s := range res[p].Selected {
			seen[s.ID] = true
		}
		for i, c := range pots[p].Candidates {
			if taken[p][i] || seen[c.ID] || cost[p][i] > budget {
				continue
			}
			taken[p][i] = true
			seen[c.ID] = true
			res[p].Selected = append(res[p].Selected, c)
			res[p].Used += cost[p][i]
			budget -= cost[p][i]
		}
		return budget
	}
	left := 0
	for p := range pots {
		left += fill(p, pots[p].Budget)
	}
	if opts.CarryOver {
		for p := range pots {
			if left == 0 {
				break
			}
			before := res[p].Used
			left = fill(p, left)
			res[p].Budget += res[p].Used - before
		}
	}
	for p := range res {
		sortOutput(res[p].Selected, opts)
	}
	return res, nil
}

// FillOne selects candidates of a single list under one budget.
func FillOne(cands []Scored, budget int, opts BudgetOptions) ([]Scored, error) {
	res, err := Fill([]Pot{{Budget: budget, Candidates: cands}}, BudgetOptions{Count: opts.Count, Order: opts.Order, OrderTimeField: opts.OrderTimeField})
	if err != nil {
		return nil, err
	}
	return res[0].Selected, nil
}

func sortOutput(xs []Scored, opts BudgetOptions) {
	if opts.Order == ByScore {
		sortScored(xs)
		return
	}
	sort.SliceStable(xs, func(a, b int) bool {
		ta, oka := xs[a].Time(opts.OrderTimeField)
		tb, okb := xs[b].Time(opts.OrderTimeField)
		switch {
		case oka != okb:
			return !oka
		case oka && !ta.Equal(tb):
			return ta.Before(tb)
		}
		return xs[a].ID < xs[b].ID
	})
}
