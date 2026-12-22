# 11 – Roadmap (proposal) [V]

Every milestone is runnable, tested, documented and published as a version.

**v0.1 – Foundation.** Module skeleton, CI (tests, race, fuzz, benchmarks, lint), package `vec`, script for
reference values, German test corpus.

**v0.2 – Tokenizer.** `tokenize` with WordPiece and Unigram, loading from `tokenizer.json`, exact agreement with
the reference for the candidate models (TOK-030).

**v0.3 – Encoder float32.** BERT and XLM-R, safetensors, pooling, normalization, roles and prefixes, agreement
with the reference (ENC-050), overall API `embed`, model package with manifest, CLI `fetch` and `embed`.
From here on urbs42 is usable (memory retrieval).

**v0.4 – Fast.** int8 quantization (ENC-040–043), optimized kernels, parallelization, CLI `quantize` and `bench`,
fix the performance targets. Decision on the default model (OFE-01).

**v0.5 – Index.** Exact search, namespaces, metadata filters, int8 storage, atomic persistence, rebuild,
CLI `search` and `inspect`.

**v0.6 – Selection.** `pick` (formerly `select`, ADR-001) with scoring, MMR, duplicates, budget pots and semantic cache.

**v0.7 – Names and patterns.** `match` with gazetteer, German normalization, inflection, patterns; fuzzy search.

**v0.8 – Condense.** `summarize` with sentence splitting, grouping, TextRank. Examples with gopher-learn.

**v0.9 – Large.** HNSW with a quality limit (IDX-021/022), memory mapping, compaction of the index.

**v0.10 – More accurate.** `rerank` and `nli` (OFE-04 decided: mDeBERTa-v3). Done: DeBERTa-v2
and XLM-R classification heads (ADR-019, ADR-021), `nli` (ADR-020), `rerank` and `fetch` (ADR-021), `stats` (ADR-022).

**v1.0 – Stable API.**
