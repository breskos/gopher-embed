// Package summarize splits text into sentences, groups similar vectors and
// chooses the most central sentences for an extractive summary without a
// language model (SUM-001 ff.).
//
//   - Splitter splits German or English text into sentences with byte and
//     rune offsets. Abbreviations, ordinal dates, initials, decimals and
//     quotations do not end a sentence; the list of abbreviations can be
//     extended (SUM-001–003).
//   - Group clusters vectors by a similarity threshold, with single or
//     average linkage, deterministically; each Group reports its members,
//     centroid, medoid and coherence (SUM-010–012).
//   - Summarize ranks items with TextRank over the similarity graph,
//     applies weights, an item count or token budget, and optional
//     diversity by MMR (package pick), then returns the chosen items in
//     their original order (SUM-020–024).
//
// Vectors come from package encoder or any other source; the package does
// not depend on a model. Examples that use gopher-learn for k-means and
// drift detection are in examples/ with their own go.mod (SUM-013,
// API-031).
package summarize
