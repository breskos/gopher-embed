# Changelog

All notable changes are listed here. Versions follow semantic versioning;
before v1.0.0 minor versions may break the API (NFA-042).

## v0.11.0 (2026-12-22)

- Faster encoder (ADR-023): attention in blocks with the matrix kernels, softmax
  and GELU in float32. On an Apple M4, 1.1 to 1.9 times faster than v0.10.0; long
  texts gain the most. Embeddings differ from v0.10.0 by about 1e-7 per
  component; indexes need no rebuild.
- Optional SIMD kernels for arm64 with Go 1.27 and `GOEXPERIMENT=simd`: 2.1 to 4.6
  times faster than v0.10.0, exact search 2 times. No assembly. The encoder gives
  bit-identical results with and without them.
- The recall of the approximate search is tested on embeddings of 3,756 real
  German sentences (IDX-022): recall@10 is 0.992 with default settings. Retrieval
  quality on the same set is in `docs/performance.md`.
- Notes on training embeddings in `docs/13-training-notes.md` (OFE-09, not decided).

## v0.10.0 (2026-12-22)

- **Network access:** besides the CLI, `fetch.Package`, `fetch.Ensure` and
  `rerank.Setup` download models when the application calls them. All other
  packages still work on local files only (LP-7, ADR-021).
- The documentation gives the correct license of both rerankers: Apache-2.0.
- README with performance, limits and model licenses; the `index` documentation
  describes the approximate search; examples for `encoder`, `fetch`, `nli`,
  `rerank`, `stats` and `summarize` (NFA-032, NFA-040).
- CI downloads both rerankers, so their logits are checked on every run.
- `stats` (ADR-022): per-operation speed figures (calls, items, median and 95th percentile
  over the last 256 calls, items per second, runtime) for `embed`, `rerank` and `nli`,
  read with `stats.Snapshot()`. `stats.Probe` runs a fixed workload for a comparable
  measurement. The CLI command `gopher-embed probe` measures the embedding model and the
  rerankers. See `docs/guide-stats.md`.
- Experiment scripts for the reranker candidates (`scripts/experiment/rerank`) are in the
  repository now, without the evaluation data.
- `rerank` (RNK-001, RNK-002, ADR-021): cross-encoder scores for a query and
  passages, `Score` returns one logit per passage. `Setup(ctx, root, size)` with
  `rerank.Large` (`BAAI/bge-reranker-v2-m3`) or `rerank.Small`
  (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), each at a pinned commit, downloaded
  once with `fetch.Ensure`. `ParseSize` for a command-line switch. Measured on German
  data: GermanDPR nDCG@10 0.864 (Large) and 0.830 (Small), PAWS-X 0.950 and 0.922
  (`docs/guide-rerank.md`).
- XLM-R sequence classification head in package encoder (ADR-021): the
  `RobertaClassificationHead` (dense, tanh, out_proj) of
  `XLMRobertaForSequenceClassification` checkpoints. Logits match transformers
  within 1e-4 for both rerankers (`TestReferenceRerankModels`).
- Package `fetch` (API-020, ADR-021): `Package` downloads a model package at a
  revision, `Ensure` only when the directory does not hold the pinned commit.
  The `fetch` command uses it.
- `nli.Model` (RNK-010, RNK-012, ADR-020): premise and hypothesis classified as
  entailment, neutral or contradiction, with one probability per label; batch
  and single results are identical. `nli.Load` rejects models without a
  classification head. Tested with the tiny DeBERTa model and, when cached, the
  OFE-04 model.
- DeBERTa-v2/v3 architecture in package encoder (ENC-004, ADR-019): disentangled
  attention with c2p and p2c, logarithmic relative position buckets,
  layer-normed relative embeddings. Classification heads (pooler and
  classifier) with `Model.Classify`, `Labels`, `HasClassifier` and `Softmax`.
  The OFE-04 NLI model mDeBERTa-v3 reproduces the transformers logits on German
  PAWS-X pairs within 1e-4. DeBERTa models can be quantized and saved as
  `model.gemb`.

## v0.9 (2026-11-28)

- Approximate search: HNSW graph per namespace from 5,000 live entries
  (IDX-021, IDX-023, ADR-010). Parameters M, EfConstruction, EfSearch and seed;
  filters and deletions applied inside the search; recall@10 = 1.000 on
  clustered 100,000 × 384 vectors, search 0.58 ms per query with the default
  EfSearch 24 (target < 1 ms).
- Index file format version 2: column blocks, graph persisted, parameters in
  the header; version 1 files are still read. Namespaces with a graph are
  saved in memory order, see ADR-010 (deviation from IDX-042).
- `LoadOptions.Map`: vectors served from the mapped file where aligned (ENC-013).

## v0.8 (2026-11-27)

- `summarize.Splitter` (SUM-001–003): German and English sentences with byte
  and rune offsets; abbreviations, initials, ordinal dates, decimals,
  ellipses and quotations handled; extendable abbreviation list (ADR-018).
- `summarize.Group` (SUM-010–012): deterministic clustering on cosine
  similarity with single or average linkage, threshold and group count;
  `Cluster` with members, centroid, medoid and coherence.
- `summarize.Summarize` (SUM-020–024): TextRank over the similarity graph,
  weights, item count and token budget, MMR diversity, original order.
- `examples/`: k-means, drift detection and classification with gopher-learn
  on real embeddings, in a module of their own; CI builds them (SUM-013,
  API-031).
- Not yet: topic words with TF-IDF (SUM-030, KANN).

## v0.7 (2026-11-27)

- `match.Gazetteer` (MAT-001 ff.): known names with types and variants,
  found in one pass (Aho-Corasick) with byte and rune offsets; case, ä/ae,
  ß/ss, accents, hyphens and spaces folded; word boundaries; genitive
  endings ("Leas", "Jonas'") and declined place names ("zum Goldenen
  Hirschen"); overlaps resolved by length and `TypeOrder`; ambiguous names
  with all candidates; entries added and removed while `Find` keeps
  running. 1,000 entries, 30 words: 7.3 µs (MAT-032).
- Optional fuzzy matching (Damerau-Levenshtein with a length-dependent
  limit) and phonetic matching (Kölner Phonetik); `Distance` and
  `ColognePhonetic` are exported.
- `match.Extractor`: phone numbers (format replaceable), amounts in cents
  (also in words), times in minutes with all readings ("um sieben" →
  7:00 and 19:00), dates against a reference date ("nächsten Freitag", "in
  drei Tagen"), numbers in digits and words; custom patterns with a
  conversion function (MAT-020 ff.).
- `match.Language`: German and English as tables of words and rules
  (OFE-08), adaptable for a game world.
- Guide [`docs/guide-match.md`](docs/guide-match.md), ADR-017.

## v0.6.1 (2026-11-27)

- `tokenize.LoadDir`: `tokenizer.json`, otherwise `sentencepiece.bpe.model`
  (XLM-R), otherwise `vocab.txt` with `tokenizer_config.json`, each exactly
  like transformers builds it (TOK-002, ADR-015). `FromVocab`,
  `FromSentencePiece`, `VocabOptions`.
- BPE model with `ByteLevel` pre-tokenizer, decoder and post-processor,
  `RobertaProcessing` with `trim_offsets`, `Strip` normalizer, model type
  inferred for older files; matches GPT-2 and four synthetic BPE tokenizers
  exactly (TOK-014).
- `embed.Load` and `gopher-embed fetch` accept models without
  `tokenizer.json`.
- Encoder working memory is reused across calls; index search allocates
  independently of the index size; fewer tokenizer allocations (NFA-013,
  ADR-016).
- `model.gemb` is memory-mapped on macOS, Linux and BSD, and its tensors are
  views instead of copies: e5 int8 loads in 29 ms and leaves 1 MB on the Go
  heap (ENC-013). `encoder.WithoutMemoryMap()` reads instead.
- Guide [`docs/guide-model.md`](docs/guide-model.md): preparing a model.
- OFE-08 decided: sentence splitting and patterns for German and English.

## v0.6

- `pick` (SEL-001 ff.): `Scorer` combines relevance, recency (half-life in
  simulation time) and importance with weights, min-max or fixed scaling,
  and explains every score; `MMR`; `RemoveDuplicates` keeping the higher
  score, the more important or the newer entry; `Fill` with token-budget
  pots and carry-over, output by score or chronological; semantic `Cache`
  with scope, threshold, LRU, maximum age and hit/savings counters.
- Guide `docs/guide-retrieval.md`: model, index, search, selection, cache.

## v0.5

- `index`: vector index with namespaces, typed metadata (string, int,
  float, time, bool, tags), filter expressions applied during the search,
  exact top-k search with deterministic ordering, batch search, float32 or
  int8 storage with optional rescoring, deletion marks and compaction,
  namespace delete/copy/rename (IDX-001 ff., ADR-014).
- Persistence to a directory with one file per namespace (default, OFE-05
  decided; only changed namespaces are written) or to one file, atomic,
  deterministic, checksummed, fuzz-tested; model ID checked on load (LP-5).
- `index.Rebuild` from documents and an encoder; `embed.Model` gained
  `EmbedDocuments`.
- CLI: `index`, `search`, `inspect`.
- `fileformat.DecodeFile` reads files with one allocation (faster loading
  of indexes and int8 models).

## v0.4

- int8 models: weights and the word embedding table stored as int8 with
  per-channel scales, arithmetic in float32 (ADR-013). e5-small: 471 MB →
  137 MB, quality within ENC-042 (mean cosine 0.99987).
- `model.gemb` format for quantized models (ENC-012), loaded automatically.
- `gopher-embed quantize` with a quality report, `gopher-embed bench`.
- Faster on many cores: matrix products split by rows and columns,
  row-wise steps parallel. Batch throughput 58 → 122 sentences/s on an M1.
- `tokenize.Encoding.Len` has a value receiver.
- OFE-03 decided: pure Go. Performance targets fixed (docs/performance.md).
- OFE-01 decided: default model `intfloat/multilingual-e5-small`
  (`embed.DefaultModel`); `gopher-embed fetch` without arguments loads it.

## v0.3

- `encoder`: BERT and XLM-RoBERTa forward pass in pure Go; safetensors F32,
  F16, BF16; mean/CLS/max/mean-sqrt-len pooling and normalization from the
  sentence-transformers files; weight checks with tensor names (ENC-011).
  Inputs are packed without padding, so single and batch results are
  bit-identical (ADR-012). Matches sentence-transformers within 1e-6.
- `embed`: `Load`, `Embed`, `EmbedOne`, `EmbedChunks`, the `Embedder`
  interface, roles with prefixes from the package, long texts truncated or
  chunked, optional `slog` logging, manifest with SHA-256 checksums.
- `gopher-embed fetch`, `embed` and `manifest` commands.
- `tokenize.TrimSpacePython`.
- `internal/safetensors`; edge tiles in the matrix kernel (single sentences
  2.3× faster).
- Tiny XLM-R test model; tiny packages carry a manifest.

## v0.2

- `tokenize`: loads Hugging Face `tokenizer.json` and reproduces tokenizers
  0.20.3 exactly (IDs, tokens, rune and byte offsets) for
  multilingual-e5-small, paraphrase-multilingual-MiniLM-L12-v2 and the tiny
  test tokenizers (TOK-030). Unigram and WordPiece models; NFC/NFD/NFKC/NFKD,
  Lowercase, StripAccents, BertNormalizer, Replace, Prepend and Precompiled
  normalizers; BertPreTokenizer, WhitespaceSplit and Metaspace; Template,
  Bert and Roberta post-processing; pairs, truncation, batch padding,
  `Count`, `Decode`. Unsupported components fail with their name (TOK-001).
- `internal/unicodedata`: Unicode 16.0 tables generated from the UCD, UAX #29
  grapheme clusters and UAX #15 normalization, passing the official
  conformance tests (ADR-004).
- CI job `reference` downloads the pinned tokenizer files and runs the
  reference tests; they fail instead of skipping when files are missing.

## v0.1

- Package layout with documented placeholders for all packages
  (`tokenize`, `encoder`, `index`, `pick`, `match`, `summarize`, `embed`).
- The scoring and selection package is called `pick` instead of `select`,
  which is a Go keyword (ADR-001).
- `vec`: dot product, cosine, norms, normalization, mean, weighted mean,
  centroid, medoid, distance, float32/float64 conversion without allocation,
  per-vector int8 quantization (ENC-070 – ENC-072).
- Internal numeric kernels with deterministic parallel matrix multiplication
  (ADR-002, ADR-008).
- Internal binary file container with checksum and atomic file writes
  (ADR-007).
- German test corpus and similarity triples (TOK-031, ENC-053).
- Script for Python reference values with pinned versions (ADR-006); reference
  values for both candidate models and a tiny float16 BERT test model are
  checked in under `testdata/`.
- CI workflow: tests with race detector on Linux, macOS and Windows,
  cross-builds including 32-bit, lint, coverage, fuzzing, benchmarks.
- Command `gopher-embed version`.
