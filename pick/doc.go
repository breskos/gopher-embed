// Package pick chooses the best candidates for an LLM prompt (SEL-001 ff.):
//
//   - Scorer combines relevance, recency (exponential decay with a
//     half-life, relative to a given simulation time) and importance with
//     weights, after bringing each to [0, 1], and explains every score.
//   - MMR selects relevant and at the same time different candidates;
//     RemoveDuplicates drops near-duplicates and keeps the preferred one.
//   - Fill takes candidates under token budgets, with several pots and
//     optional carry-over of unused budget; the token counter of the
//     target LLM is passed in.
//   - Cache returns an earlier result for a similar request within a scope
//     (semantic cache) and counts hits and savings.
//
// The requirements call this package "select", which is a Go keyword; see
// docs/adr/001-package-name-pick.md. Requirement IDs keep the SEL prefix.
//
// The package works on candidate lists from any source and does not depend
// on the index package (SEL-040). Equal scores are always ordered by ID, so
// results are deterministic (SEL-041). Similarity thresholds depend on the
// embedding model (ADR-009) and are always options, never constants.
//
// See docs/guide-retrieval.md for a complete pipeline.
package pick
