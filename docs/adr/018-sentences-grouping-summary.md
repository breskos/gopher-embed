# ADR-018: Sentences, groups and extractive summaries

Status: accepted (2026-11-27)

## Context

v0.8 builds `summarize` from `docs/06-summarize.md`: split German and
English text into sentences, group similar vectors, and choose central
sentences for a summary without a language model. The examples show how
gopher-learn's k-means and drift detection apply to embeddings (SUM-013,
API-031).

## Decisions

- **Sentence splitting is rules, not a model.** A terminator (`.`, `!`,
  `?`, `…`) ends a sentence when white space and a capital, a digit or an
  opening quote follow it, closing quotes (including German „“) stay with
  the sentence, and a line break always ends one. A dot does not end a
  sentence after an abbreviation from a list (`z.B`, `Dr`, `e.g`), after a
  single letter (initials, and "z. B." with spaces), after a number when a
  lower-case word or a month follows ("am 3. April"), or before a
  lower-case word. Decimals and times have no space after the dot and never
  split. The list can be extended per splitter (SUM-002).
  *Consequence:* the splitter is not perfect. Unusual abbreviations and
  sentences that start with a lower-case word are missed. Tests document
  the expected behaviour; a Python reference does not exist for this step,
  so the expectations are hand-written.
- **Grouping** (SUM-010, SUM-011) is agglomerative clustering on cosine
  similarity. `Single` linkage merges groups along chains, which is what a
  threshold over pairs means (SUM-010); `Average` linkage uses the mean of
  all member pairs (SUM-011). Merging stops when the best similarity falls
  below the threshold, and continues while more than `MaxGroups` remain.
  The Lance-Williams update keeps the cluster similarities exact. Ties go
  to the lowest index, so results are deterministic. Cost is O(n³) in the
  number of vectors, adequate for the sentence counts of a summary.
- **Group statistics** (SUM-012): members, centroid, medoid and coherence.
  The centroid comes from `vec.Centroid` and is a unit vector (mean
  direction); the medoid from `vec.Medoid`.
- **TextRank** (SUM-020) is the stationary distribution of a random walk
  on the similarity graph, with damping 0.85 and cosine edges clipped at 0.
  It is computed by power iteration and stops at 1e-10. Items with a weight
  (importance, recency; SUM-023) are multiplied by it, and a non-positive
  weight excludes the item.
- **Selection**: items are taken in score order under an item count and a
  token budget (SUM-021); an item that does not fit is skipped and a
  shorter one may still follow. With `Diverse`, the order comes from MMR
  (`pick.MMR`, SUM-024) instead; λ = 0 means the default 0.7 there. The
  result is returned in original order (SUM-022).
- **Dependency direction:** `summarize` imports `pick` (for MMR) and `vec`.
  `pick` does not import `summarize`.
- **gopher-learn** is not a dependency of the library (API-030). The
  examples live in `examples/`, a module of their own that requires
  gopher-learn and replaces gopher-embed with the local checkout.
  The CI builds and vets them; running them needs a model package.
- **Not done:** topic words with TF-IDF and a stop-word list (SUM-030,
  KANN) are postponed to a later milestone.

## Consequences

The package has no model dependency and works on any vectors. Splitting is
fast (44 MB/s). Average linkage and Summarize are quadratic or cubic in the
number of items, fine for hundreds of sentences, not for tens of thousands.
