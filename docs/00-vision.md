# 00 – Vision, scope, guiding principles, glossary

## Vision

Understand text without asking a generative language model. gopher-embed turns sentences into vectors,
finds similar items in milliseconds, recognizes known names and summarizes texts extractively. Everything
runs in the application's own Go process, on ordinary CPUs, without a server, GPU or internet.

This saves applications LLM calls, makes their prompts smaller and more relevant, and keeps them working
when no LLM is reachable.

## Goals

- Embeddings in pure Go whose values demonstrably match the reference (`sentence-transformers`).
- Good quality for German, and for other languages through multilingual models.
- A vector index with separate areas (namespaces), metadata filters and atomic persistence.
- Tools around retrieval: scoring by relevance, recency and importance, diverse selection,
  selection under a token budget, semantic cache.
- Light text tools without a neural network: name recognition, patterns, sentence splitting.
- Seamless interplay with gopher-learn (vectors as input for classifiers and k-means).

## Non-goals

- **No text generation.** No decoder, no chat, no LLM inference. [E]
- **No training of encoders.** Models are loaded, not trained or fine-tuned.
  gopher-learn trains classifiers on embeddings.
- No GPU support, no BLAS, no ONNX runtime binding.
- No distributed index and no database. The index lives in the process and in a file.

## Guiding principles

**LP-1 Pure Go.** [E] No dependencies outside the standard library, no cgo. As in gopher-learn.

**LP-2 Own repository, importable.** [E] gopher-embed is an independent Go module that urbs42
and other projects import.

**LP-3 Provably correct.** [V] Tokenizer and encoder are tested against checked-in reference values.
Deviations above a tolerance make the CI fail.

**LP-4 Reproducible.** [V] Same input, same model, same configuration → bit-identical result,
independent of the number of CPU cores. Randomness (e.g. in the HNSW graph) only with a seed.

**LP-5 Derived data.** [V] Vectors and indexes carry the identifier of the model that produced them.
They can be recomputed from the source texts and are never silently mixed when the model changes.

**LP-6 Packages usable on their own.** [V] Whoever needs only the index or only name recognition
does not have to load a model.

**LP-7 No network at runtime.** [V] The library loads models only from local files. Downloading happens
only on explicit invocation: with the command-line tool, or when the application calls `fetch.Package`,
`fetch.Ensure` or `rerank.Setup` (changed in v0.10, ADR-021). No other package uses the network.

**LP-8 Small and fast enough for services.** [V] Memory use and latency are measured, documented
and guarded against regressions in the CI.

## Package overview

| Package | Purpose | ID prefix |
|---|---|---|
| `tokenize` | Text → token IDs | TOK |
| `encoder` | Token IDs → embedding | ENC |
| `vec` | Vector helper functions | ENC (section vec) |
| `index` | Storing and searching vectors | IDX |
| `pick` | Scoring, diverse selection, budget, cache | SEL |
| `match` | Finding names, terms and patterns in text | MAT |
| `summarize` | Sentences, groups, extractive summary | SUM |
| `rerank`, `nli` | Cross-encoder, entailment/contradiction | RNK |
| `embed` | Convenient overall API, model management | API |
| `fetch` | Downloading model packages at a pinned commit | API |
| `stats` | Speed figures and probes (ADR-022) | – |
| `cmd/gopher-embed` | Command-line tool | API |

## Glossary

| Term | Meaning |
|---|---|
| Embedding | Vector of fixed length that represents the meaning of a text |
| Encoder | Transformer model that turns text into embeddings (BERT, XLM-R) |
| Pooling | Combining the token vectors into a sentence vector (mean, CLS) |
| Role | Whether a text is embedded as a search query (`query`) or as a document (`passage`) |
| Namespace | Separate area in the index (in urbs42: one character) |
| HNSW | Hierarchical Navigable Small World, a graph for fast approximate search |
| MMR | Maximal Marginal Relevance, selecting results that are relevant and at the same time different |
| Gazetteer | List of known names with variants |
| Reference values | Target results generated with Python, against which tests run |
| Model package | Directory with weights, tokenizer, configuration and manifest |
