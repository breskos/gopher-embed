# Performance

Measured values, updated with every milestone (LP-8, NFA-014). Targets that
the requirements leave open are fixed here once measured.

Machine: Apple M1 (4 performance + 4 efficiency cores), macOS, Go 1.27.4.
Command: `go test -run '^$' -bench . ./internal/kernels/ ./vec/`

## Kernels (v0.1)

Matrix multiplication `c = a · bᵀ`, shapes of one layer of a 384-dimensional
MiniLM-L12 model. Details and consequences in
[ADR-008](adr/008-kernel-spike.md).

| Shape (tokens × out × in) | naive | tiled, 1 core | tiled, all cores |
|---|---|---|---|
| 16 × 384 × 384 | 1.7 GFLOP/s | 23.8 GFLOP/s | 52 GFLOP/s |
| 16 × 1536 × 384 | 1.7 | 23.8 | 75 |
| 16 × 384 × 1536 | 1.6 | 24.7 | 56 |
| 64 × 384 × 384 | 1.7 | 23.8 | 64 |
| 64 × 1536 × 384 | 1.7 | 23.5 | 84 |
| 64 × 384 × 1536 | 1.6 | 24.3 | 72 |

| Operation | Time |
|---|---|
| dot product, 384 float32 | 108 ns |
| dot product, 384 int8 | 125 ns |

## Tokenizer (v0.2)

`go test -run '^$' -bench Encode ./tokenize/`, one core. "short" is
"Lea trinkt Kaffee im Café Krone." (≈ 11 tokens), "long" is a 70-word
paragraph repeated to ≈ 530 characters.

| Tokenizer | short | long | allocations (short) |
|---|---|---|---|
| multilingual-e5-small | 13.8 µs | 194 µs | 139 |
| paraphrase-multilingual-MiniLM-L12-v2 | 13.7 µs | 202 µs | 167 |
| tiny Unigram | 8.3 µs | – | 151 |
| tiny WordPiece | 12.7 µs | 199 µs | 137 |

TOK-040 (< 20 µs per sentence) is met. The second part of TOK-040 (no
allocations with a reused encoder) is not done yet.

## Encoder, float32 (v0.3)

`go test -run '^$' -bench 'Embed/multilingual' ./encoder/`, multilingual-e5-small
(12 layers, 384 dimensions). "sentence" is one 11-token sentence, "batch32"
32 sentences of 14 – 25 tokens.

| | 1 core | all cores |
|---|---|---|
| one sentence | 43 ms | 17 ms |
| batch of 32 | 24 sentences/s | 58 sentences/s |

Pure Go, no assembly, float32. Targets NFA-010 – NFA-012 are decided in
v0.4 (ADR-008).

## Encoder, v0.4 (pure Go, decided targets)

`gopher-embed bench <package>` on an Apple M1 (4 performance + 4
efficiency cores), multilingual-e5-small, one 11-token sentence, batches of
64 German sentences.

| | float32 | int8 (ADR-013) |
|---|---|---|
| load | 1.28 s | 0.43 s |
| heap after load | 471 MB | 137 MB |
| one sentence, 1 core | 42.7 ms | 45.8 ms |
| one sentence, 8 cores | 17.1 ms | 18.0 ms |
| throughput, 1 core | 25 sentences/s | 24 sentences/s |
| throughput, 8 cores | 122 sentences/s | 110 sentences/s |
| tokenizer, one sentence | 15.7 µs | 13.8 µs |

**Targets fixed in v0.4** (pure Go, OFE-03; reference machine M1, int8
small model). The target system for urbs42 is a Mac Studio or Mac mini with
more cores, which raises throughput further.

| Requirement | Original target | Fixed target | Measured |
|---|---|---|---|
| NFA-010 one sentence | < 20 ms, 1 core | ≤ 50 ms on 1 core, ≤ 20 ms on all cores | 45.8 ms / 18.0 ms |
| NFA-011 throughput | ≥ 200 sentences/s | ≥ 100 sentences/s on 8 cores | 110 |
| NFA-012 memory | < 200 MB | < 200 MB | 137 MB |
| TOK-040 tokenizer | < 20 µs | < 20 µs | 14 µs |

## Index (v0.5)

`go test -run '^$' -bench 'Search|Load' ./index/`, Apple M1.

| | float32 | int8 | target (IDX-050) |
|---|---|---|---|
| exact search, 10 000 × 384, top 10 | 0.38 ms | 0.38 ms | < 1 ms |
| same with a filter on half the entries | 0.32 ms | 0.29 ms | |
| load 100 000 × 384 | 196 ms | 126 ms | < 200 ms |

## Memory reuse and mapping (v0.6.1)

ADR-016. Measured on the same M1 under load from other processes, so only
the ratios are meaningful; latency and throughput did not change within
noise (A/B against v0.6).

| | before | after |
|---|---|---|
| e5 int8 load (`model.gemb`) | 70–93 ms (read, copied) | 29 ms (memory-mapped) |
| Go heap after loading e5 int8 | 114 MB | 1 MB (weights in the page cache) |
| bytes per `Embed`, 32 sentences | 9.2 MB | 0.6 MB |
| bytes per `Embed`, one sentence | 265 KB | 72 KB |
| allocations per `Encode`, e5, short sentence | 139 | 76 |

In steady state the encoder allocates only its result and a constant
amount for goroutines; index search allocates the same for 8,192 and
163,840 entries (NFA-013). Both are checked by tests.

## Names and patterns (v0.7)

`go test -run '^$' -bench . ./match/`, Apple M1. 1,000 entries (persons
with first and last name as variants, places), a sentence of 30 words.

| | time | allocations |
|---|---|---|
| `Gazetteer.Find`, exact (MAT-032: < 10 µs) | 7.3 µs | 6 |
| same with `Fuzzy` | 94 µs | 5 |
| same with `Phonetic` | 22 µs | 124 |
| `Gazetteer.Add` of all 1,000 entries | 5 ms | |
| `Extractor.Extract`, sentence with date, time, phone and amount | 21 µs | 128 |

## Sentences, groups and summaries (v0.8)

`go test -run '^$' -bench . ./summarize/`, Apple M1.

| | time | allocations |
|---|---|---|
| `Splitter.Split`, 8 KB text | 132 µs (44 MB/s) | 58 |
| `Group`, Average linkage, 200 vectors × 384 | 29 ms | 1,014 |
| `Summarize`, 200 items × 384, 5 items, MMR | 41 ms | 539 |

## Approximate search (v0.9)

`HNSW_LARGE=1 go test -run TargetSize -v ./index/`, Apple M1, 100,000 × 384
clustered vectors, fresh queries, ef 64 (ADR-010).

| | result | target |
|---|---|---|
| build | 3.1 min | — |
| recall@10 | 1.000 | ≥ 0.95 |
| search per query, ef 64 | 2.0 ms | — |
| search per query, ef 24 (default) | 0.58 ms | < 1 ms |
| recall@10 at ef 24 | 1.000 | ≥ 0.95 |

Uniformly random vectors in 384 dimensions give recall@10 = 0.089 at the same
size; see ADR-010.

### Real German embeddings (after v0.10)

`go test -run TestRecallRealEmbeddings -v ./index/` with multilingual-e5-small, run
in the `reference` job of CI (2026-12-22). The documents are 3,756 sentences from
the German PAWS-X test pairs, the 860 queries are sentences with at least one
paraphrase among them. The other pairs share almost all words but mean something
else. Recall compares with exact float32 search; hit and MRR count the paraphrases
found.

| Search | recall@10 | hit@1 | hit@10 | MRR@10 |
|---|---|---|---|---|
| word overlap, no model | — | 0.488 | 0.992 | 0.661 |
| exact, float32 | 1 | 0.502 | 0.994 | 0.673 |
| exact, int8 | 0.986 | 0.493 | 0.993 | 0.667 |
| graph, ef 12 | 0.976 | 0.499 | 0.991 | 0.670 |
| graph, ef 24 (default) | 0.992 | 0.500 | 0.992 | 0.671 |
| graph, ef 48 | 0.998 | 0.501 | 0.993 | 0.672 |

What this shows, and what it does not:

- The default graph is above the limit of 0.95 (IDX-022) on real embeddings, and the
  approximation costs almost no retrieval quality. The set is small, though: 100,000
  vectors have only been measured with synthetic data.
- The model is hardly better than counting common words here. PAWS-X is built that
  way: right and wrong sentences use the same words, and telling them apart needs a
  cross-encoder (see [guide-rerank.md](guide-rerank.md)).
- The set tests paraphrases, not questions with answers in longer passages. That
  still has to be measured on a set such as GermanQuAD.

## Blocked attention and SIMD (after v0.10)

ADR-023. `go test -run '^$' -bench Forward ./encoder/`, **Apple M4** (the tables
above are from an M1), random weights in the shape of e5-small, one text, all
cores. The SIMD column needs `GOEXPERIMENT=simd`, Go 1.27 and arm64.

| Tokens | v0.10.0 | pure Go | SIMD |
|---|---|---|---|
| 16 | 11.3 ms | 8.9 ms | 5.3 ms |
| 128 | 63 ms | 49 ms | 24 ms |
| 512 | 395 ms | 214 ms | 88 ms |

Exact search over 10,000 × 384 float32 vectors: 0.078 ms, 0.075 ms and 0.039 ms.

With the real models on amd64 (CI runners, pure Go), the reference tests of package
`encoder` took 110 s instead of 149 s, those of `embed` 15.3 s instead of 20.6 s. These
are single runs on shared machines, so only a rough confirmation.

## Reranking and probes (v0.10)

`gopher-embed probe` on the same M1; workloads and caveats are in
[guide-stats.md](guide-stats.md).

| | p50 per call | items per second |
|---|---|---|
| embed multilingual-e5-small, 16 sentences | 132 ms | 114 |
| rerank Small, 20 short passages | 262 ms | 71 |
| rerank Large, 20 short passages | 4.39 s | 4.5 |

Cost grows with passage length: with passages of 100 to 300 tokens, Small
needs about 0.56 s per pair ([guide-rerank.md](guide-rerank.md)).
