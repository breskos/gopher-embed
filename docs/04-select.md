# 04 – Scoring, selection, budget, cache (`pick`)

The package is named `pick` instead of `select`, because `select` is a Go keyword (see `docs/adr/001-package-name-pick.md`).

An index returns what is similar. A good prompt needs more: the right mix of relevant, current and important,
without repetition, fitting into the space available in the prompt.

## Scoring

**SEL-001 MUST [V]** Combined score from relevance (similarity), recency and importance with configurable
weights: `score = w_rel · rel + w_akt · akt + w_wicht · wicht`.

**SEL-002 MUST [V]** Recency as exponential decay with a half-life; the reference time is passed in
(simulation time, not system time).

**SEL-003 MUST [V]** Each component is brought to [0, 1] before weighting (min-max over the candidates or
a fixed scale, selectable).

**SEL-004 MUST [V]** The fields for time and importance are given by metadata names, not hard-wired.

**SEL-005 MUST [V]** Explainability: for every selected entry, the individual values (rel, akt, wicht) and
the total score are returned.

## Diversity

**SEL-010 MUST [V]** MMR selection with a parameter λ between relevance and diversity.

**SEL-011 MUST [V]** Removal of near-duplicates via a similarity threshold; the more important or the newer
entry stays (selectable).

## Budget

**SEL-020 MUST [V]** Selection under a token budget: entries are taken in score order until the budget is used
up. The token count is a passed function `func(string) int`, because the tokenizer of the target LLM is
different from the encoder's.

**SEL-021 MUST [V]** Several pots with their own budget in one call (e.g. 300 tokens of memories, 150 tokens of
facts, 100 tokens of reflections); unused budget can be passed on to other pots.

**SEL-022 SHOULD [V]** Output sorted either by score or chronologically.

## Semantic cache

**SEL-030 SHOULD [V]** A cache that returns an earlier result for a request (vector + key metadata such as
character, task) when the similarity is above a threshold.

**SEL-031 SHOULD [V]** Limits by number and age (simulation time), eviction by LRU.

**SEL-032 SHOULD [V]** Cache hits report the similarity, so the caller can decide.

**SEL-033 SHOULD [V]** Hit rate and savings are available as metrics.

## General

**SEL-040 MUST [V]** The package works on candidate lists and does not depend on the index; it works with
results from any source.

**SEL-041 MUST [V]** Deterministic: for equal values, the identifier decides the order.
