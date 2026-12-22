# gopher-embed

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-embed.svg)](https://pkg.go.dev/github.com/breskos/gopher-embed)
[![ci](https://github.com/breskos/gopher-embed/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-embed/actions/workflows/ci.yml)

Text embeddings and text tools in pure Go: tokenizers, transformer encoder inference, a vector index,
retrieval under a token budget, reranking, natural language inference, name and pattern matching, and
extractive summarization. Only the standard library: no cgo, no GPU, no external services.

The sister library of [gopher-learn](https://github.com/breskos/gopher-learn): gopher-embed turns text into
vectors and finds what is similar, gopher-learn trains classifiers and regressors on top of them.

## Status

All packages listed below are implemented and tested. The API is not stable yet: before v1.0.0, minor
versions may break it. Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

Results are checked against the Python reference implementations: embeddings match sentence-transformers
within 1e-6 for multilingual-e5-small and paraphrase-multilingual-MiniLM-L12-v2, and the logits of the
NLI model and both rerankers match transformers within 1e-4.

## Quick start

Requires Go 1.24 or later.

```bash
go install github.com/breskos/gopher-embed/cmd/gopher-embed@latest
gopher-embed fetch    # downloads the default model intfloat/multilingual-e5-small
gopher-embed quantize models/multilingual-e5-small models/multilingual-e5-small-int8    # optional: 137 MB instead of 471 MB
```

In your module:

```bash
go get github.com/breskos/gopher-embed@latest
```

```go
m, err := embed.Load("models/multilingual-e5-small")
docs, err := m.Embed(ctx, []string{"Lea trinkt Kaffee im Café Krone."}, embed.Passage)
q, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
score := vec.Dot(q, docs[0]) // e5 vectors are normalized
```

Role prefixes such as `query: ` are part of the model package; callers never add them.

## Packages

| Package | Purpose |
| --- | --- |
| `embed` | High-level API and model packages |
| `tokenize` | WordPiece, Unigram and BPE tokenizers from `tokenizer.json`, `sentencepiece.bpe.model` or `vocab.txt` |
| `encoder` | BERT, XLM-RoBERTa and DeBERTa-v2/v3 inference, float32 and int8, classification heads |
| `vec` | Vector helpers, conversion for gopher-learn |
| `index` | Vector index with namespaces, metadata filters, atomic persistence, and HNSW for large namespaces |
| `pick` | Scoring by relevance, recency and importance, MMR, token budgets, semantic cache |
| `rerank` | Cross-encoder scores for a query and its candidates, with two pinned models |
| `nli` | Entailment, neutral or contradiction for a premise and a hypothesis |
| `match` | Known names (gazetteer, fuzzy, phonetic) and values (times, dates, amounts, phone numbers) in German and English text |
| `summarize` | Sentence splitting (German, English), grouping, TextRank summaries |
| `fetch` | Download of model packages from Hugging Face at a pinned commit |
| `stats` | Speed figures of the model calls, and probes with a fixed workload |
| `cmd/gopher-embed` | Command line tool: `fetch`, `manifest`, `embed`, `quantize`, `bench`, `probe`, `index`, `search`, `inspect` |

**Network access.** Models are loaded from local files. Only `fetch`, `rerank.Setup` (through `fetch`) and
the commands `fetch` and `probe -rerank` download anything, and only when you call them.

## Guides

- [Preparing a model](docs/guide-model.md): fetch, quantize, check, NLI models
- [Retrieval for LLM prompts](docs/guide-retrieval.md): index, search, scoring, budget, cache
- [Reranking](docs/guide-rerank.md)
- [Names and values in text](docs/guide-match.md)
- [Speed statistics and probes](docs/guide-stats.md)
- [Examples with gopher-learn](examples/README.md): k-means, drift detection, classification

## Performance

Apple M1 (8 cores), multilingual-e5-small, short sentences. Details and commands are in
[`docs/performance.md`](docs/performance.md).

| | float32 | int8 |
| --- | --- | --- |
| Size of the weights | 471 MB | 137 MB |
| One sentence, 1 core | 42.7 ms | 45.8 ms |
| One sentence, all cores | 17.1 ms | 18.0 ms |
| Throughput, all cores | 122 sentences/s | 110 sentences/s |

| | Time |
| --- | --- |
| Exact search, 10,000 vectors × 384 | 0.38 ms |
| HNSW search, 100,000 vectors × 384 | 0.58 ms |
| Finding 1,000 known names in 30 words | 7.3 µs |

These figures are from v0.4 to v0.9. The encoder has become faster since, most of all for long texts
([ADR-023](docs/adr/023-faster-kernels-and-simd.md)).

**Optional SIMD.** On arm64 with Go 1.27 or later, build your program with `GOEXPERIMENT=simd` to use vector
instructions. On an Apple M4 the encoder was then 1.7 to 2.8 times as fast as the default build, with bit-identical
embeddings. The Go packages behind it are experimental, so a later Go version may break this build.

```bash
GOEXPERIMENT=simd go build ./...
```

## Limits

- CPU only. The cost grows with text length; the reranker `Large` needs seconds for 20 short passages and
  much longer for real paragraphs ([measurements](docs/guide-rerank.md)).
- From 5,000 entries per namespace the index searches approximately. Recall@10 was 1.000 on clustered test
  vectors, 0.992 on embeddings of 3,756 real German sentences
  ([measurements](docs/performance.md#real-german-embeddings-after-v010)), but only 0.089 on uniformly random
  vectors. Large sets of real embeddings have not been measured. Check it on your data, or set `ApproximateFrom` to a negative value for exact search
  ([ADR-010](docs/adr/010-hnsw.md)).
- `match` and `summarize` have rules for German and English only.
- Similarity thresholds depend on the model and must be calibrated on your data.

## Documentation

The requirements are in [`docs/`](docs), starting with [`docs/00-vision.md`](docs/00-vision.md). The build
order is in [`docs/11-roadmap.md`](docs/11-roadmap.md), architecture decisions in [`docs/adr/`](docs/adr).
Code and documents refer to requirements by ID, such as `ENC-012`.

## License

Apache License 2.0, see [LICENSE](LICENSE). Models are not distributed with the library. Their licenses are
recorded when they are downloaded; check them, and include their notices when you distribute model files:

| Model | License |
| --- | --- |
| `intfloat/multilingual-e5-small` (default) | MIT |
| `BAAI/bge-reranker-v2-m3` (`rerank.Large`) | Apache-2.0 |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (`rerank.Small`) | Apache-2.0 |
| `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (NLI) | MIT |
