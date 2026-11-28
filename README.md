# gopher-embed

Text embeddings and text tools in pure Go: tokenizers, transformer encoder inference, a vector index,
retrieval under a token budget, name and pattern matching, and extractive summarization.
No cgo, no GPU, no external services.

The sister library of [gopher-learn](https://github.com/breskos/gopher-learn): gopher-embed turns text into
vectors and finds what is similar, gopher-learn trains classifiers and regressors on top of them.

## Status

Early development. Implemented and tested: `vec`, kernels and file container (v0.1), `tokenize`
(v0.2), `encoder` and `embed` with the `fetch` and `embed` commands (v0.3). Embeddings match
sentence-transformers within 1e-6 for multilingual-e5-small and paraphrase-multilingual-MiniLM-L12-v2.
int8 packages (`gopher-embed quantize`, v0.4) need 137 MB instead of 471 MB at the same quality.
The vector index (`index`, v0.5) keeps one namespace per character, filters by metadata during the
search and saves atomically. From 5,000 entries per namespace it uses an HNSW graph (v0.9, see
[`docs/adr/010-hnsw.md`](docs/adr/010-hnsw.md)). `pick` (v0.6) scores, deduplicates and diversifies candidates, fits them
into token budgets and caches LLM results semantically; see
[`docs/guide-retrieval.md`](docs/guide-retrieval.md). How to fetch, quantize and check a model is in
[`docs/guide-model.md`](docs/guide-model.md). `match` (v0.7) finds known names in German and English
text, also inflected or misspelled, and extracts times, dates, amounts and phone numbers without a
model; see [`docs/guide-match.md`](docs/guide-match.md). `summarize` (v0.8) splits German and English text
into sentences, groups similar vectors and picks central sentences for a summary; the examples in
[`examples/`](examples) apply gopher-learn's k-means and drift detection to embeddings.

## Quick start

```bash
go install github.com/breskos/gopher-embed/cmd/gopher-embed@latest
gopher-embed fetch    # default model intfloat/multilingual-e5-small; the only step that uses the network
gopher-embed quantize models/multilingual-e5-small models/multilingual-e5-small-int8    # optional: 137 MB instead of 471 MB
```

```go
m, err := embed.Load("models/multilingual-e5-small")
docs, err := m.Embed(ctx, []string{"Lea trinkt Kaffee im Café Krone."}, embed.Passage)
q, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
score := vec.Dot(q, docs[0]) // e5 vectors are normalized
```

Role prefixes such as `query: ` are part of the model package; callers never add them.

The default model is `intfloat/multilingual-e5-small` (MIT license, commercial use allowed; include its
license notice when you distribute the model files). See `docs/adr/009-default-model.md`. The requirements live in [`docs/`](docs), the build order in
[`docs/11-roadmap.md`](docs/11-roadmap.md) and the execution plan in
[`docs/12-execution-plan.md`](docs/12-execution-plan.md). Measured performance is in
[`docs/performance.md`](docs/performance.md). All documentation and code are in English; the
requirement documents use requirement IDs (see `CLAUDE.md`).

| Package | Purpose |
| --- | --- |
| `tokenize` | WordPiece, Unigram and BPE tokenizers from `tokenizer.json`, `sentencepiece.bpe.model` or `vocab.txt` |
| `encoder` | BERT and XLM-RoBERTa inference, float32 and int8 |
| `vec` | Vector helpers, conversion for gopher-learn |
| `index` | Vector index with namespaces, metadata filters and atomic persistence |
| `pick` | Scoring by relevance, recency and importance, MMR, token budgets, semantic cache |
| `match` | Known names (gazetteer, fuzzy, phonetic) and values (times, dates, amounts, phone numbers) in German and English text |
| `summarize` | Sentence splitting (German, English), grouping, TextRank summaries |
| `rerank`, `nli` | Cross-encoder and natural language inference (later) |
| `embed` | High-level API and model packages |
| `cmd/gopher-embed` | Command line tool |

## License

Apache License 2.0, see [LICENSE](LICENSE). Models are not distributed with the library; their licenses
are recorded in each model package's manifest.
