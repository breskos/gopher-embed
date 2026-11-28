# 06 – Sentences, groups, summary (`summarize`)

*Implemented in v0.8 (ADR-018), except SUM-030 (MAY).*

Tools to order and condense many texts without asking an LLM.

## Sentence splitting

**SUM-001 MUST [V]** Splitting German texts into sentences with offsets.

**SUM-002 MUST [V]** Abbreviations, ordinal numbers, dates, times, decimal numbers, ellipses and direct
speech („Er sagte: „Komm her!“ Dann ging er.“, "He said: 'Come here!' Then he left.") are handled correctly.
The list of abbreviations is extensible.

**SUM-003 SHOULD [V]** English as a second language.

## Grouping

**SUM-010 MUST [V]** Threshold-based grouping of vectors (entries that are more similar to each other than
the threshold end up in one group), deterministic.

**SUM-011 SHOULD [V]** Agglomerative clustering (average linkage) with a stop at a threshold or number of groups.

**SUM-012 MUST [V]** Per group: members, centroid, medoid (the most representative entry), internal similarity.

**SUM-013 MUST [V]** k-means is not re-implemented. The documentation shows how to apply k-means from
gopher-learn to embeddings (ENC-071).

## Extractive summary

**SUM-020 MUST [V]** TextRank on embedding similarity: from a set of sentences or entries, the most central
ones are selected.

**SUM-021 MUST [V]** Limit by number of sentences or token budget (as SEL-020).

**SUM-022 MUST [V]** The selected sentences appear in their original order.

**SUM-023 SHOULD [V]** Weighting of additional factors (importance, recency) in the centrality.

**SUM-024 SHOULD [V]** Redundancy is avoided (MMR, SEL-010).

## Topics

**SUM-030 MAY [V]** Topic label of a group from the most frequent meaningful words (TF-IDF, German stop-word list).
