# gopher-embed

Text embeddings and text tools in pure Go: tokenizers, transformer encoder inference, a vector index,
retrieval under a token budget, name and pattern matching, and extractive summarization.
No cgo, no GPU, no external services.

The sister library of [gopher-learn](https://github.com/breskos/gopher-learn): gopher-embed turns text into
vectors and finds what is similar, gopher-learn trains classifiers and regressors on top of them.

## Status

Early development. Implemented and tested: `vec`, the shared numeric kernels and binary file
container (v0.1), and `tokenize`, which reproduces Hugging Face tokenizers exactly for the supported
models (v0.2). The other packages are placeholders. The requirements live in [`docs/`](docs), the build order in
[`docs/11-roadmap.md`](docs/11-roadmap.md) and the execution plan in
[`docs/12-execution-plan.md`](docs/12-execution-plan.md). Measured performance is in
[`docs/performance.md`](docs/performance.md). The requirements are written in German, code and code
documentation will be in English.

| Package | Purpose |
| --- | --- |
| `tokenize` | WordPiece and Unigram tokenizers loaded from `tokenizer.json` |
| `encoder` | BERT and XLM-RoBERTa inference, float32 and int8 |
| `vec` | Vector helpers, conversion for gopher-learn |
| `index` | Vector index with namespaces, metadata filters and atomic persistence |
| `pick` | Scoring by relevance, recency and importance, MMR, token budgets, semantic cache |
| `match` | Gazetteer, fuzzy and pattern matching for German text |
| `summarize` | Sentence splitting, grouping, TextRank |
| `rerank`, `nli` | Cross-encoder and natural language inference (later) |
| `embed` | High-level API and model packages |
| `cmd/gopher-embed` | Command line tool |

## License

Apache License 2.0, see [LICENSE](LICENSE). Models are not distributed with the library; their licenses
are recorded in each model package's manifest.
