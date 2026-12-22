# 12 – Execution plan

Status: 2026-11-26. Basis: `CLAUDE.md`, `docs/00`–`11`, repository state after commit `a5c7465`
(requirements only, `go.mod`, `LICENSE`, `NOTICE`, `README.md`, `.gitignore`; no Go code yet).

This plan turns the roadmap (`11-roadmap.md`) into concrete work packages. It does not change any
requirement. Where a requirement is technically questionable, this is stated under "Findings", with a proposal.
Decisions the client has to make are collected under "Decisions needed".

---

## 1. Findings before starting

These points came up while reading the requirements. They affect early milestones and should be settled
before the corresponding code is written.

### B1 – `select` is not a valid package name (blocking, v0.1)

`select` is a Go keyword; `package select` does not compile (`expected 'IDENT', found 'select'`,
checked with Go 1.27). The package from `04-select.md` needs another name. The ID prefix `SEL` can stay.

**Decided (2026-11-26): `pick`.** The client left the choice of implementation to us.
Calls such as `pick.MMR`, `pick.Budget`, `pick.NewCache`. Recorded in `docs/adr/001-package-name-pick.md`; README and docs adjusted.

### B2 – Both candidate default models use the BERT architecture with a Unigram tokenizer (v0.2/v0.3)

`ENC-060` names `multilingual-e5-small` and `paraphrase-multilingual-MiniLM-L12-v2` as "XLM-R".
**Confirmed (v0.1, ADR-003):** both have `model_type: "bert"` / `BertModel` in `config.json`
(12 layers, 384 dimensions), but use the **XLM-R SentencePiece tokenizer** (Unigram,
250,037 tokens). The real `XLMRobertaModel` architecture (ENC-002) is only needed for `bge-m3` (ENC-061).

Consequences for the order:
- v0.2 must finish **Unigram** first (not WordPiece), otherwise none of the candidate models is usable.
- v0.3 can deliver a complete candidate model with BERT (ENC-001); XLM-R (ENC-002) is then the
  smaller second step (different position IDs, no token types).
- `config.json`, pooling, `modules.json` and `tokenizer.json` have been checked (ADR-003).

### B3 – Normalizer `Precompiled` is missing from TOK-011 (v0.2)

**Confirmed (v0.1, ADR-003):** both candidates use `Precompiled`, e5 additionally `Replace` with a regex.
`Metaspace` appears in the old format `add_prefix_space` and must be read as well.

Hugging Face `tokenizer.json` files that were converted from SentencePiece models (XLM-R, and therefore both
candidates) usually use the normalizer `Precompiled` with an embedded `precompiled_charsmap`
(double-array trie from SentencePiece). Without it, TOK-001 fails when loading (correctly, but useless), or
TOK-030 fails on special characters. Proposal: treat `Precompiled` as a MUST part of TOK-011. Also check whether
`Strip`, `Lowercase` and `Replace` with a regex pattern are needed (regex only via the standard library
`regexp`; differences from the Oniguruma syntax of `tokenizers` must be reported as unsupported where they matter).

### B4 – Performance target NFA-010 is not reachable in scalar Go (v0.4)

**Measured in v0.1 (ADR-008):** a 4×4 register tile in pure Go reaches ≈ 24 GFLOP/s on one core of the M1
(close to the scalar FMA maximum) and 52–84 GFLOP/s on all cores. The original estimate of 5–10 GFLOP/s was too pessimistic.

A 12-layer 384-dimensional model needs ≈ 42 MFLOP per token:

| Sentence length | Computation | 1 core (24 GFLOP/s) | all cores (~65 GFLOP/s) | Target NFA-010 |
|---|---|---|---|---|
| 16 tokens | ≈ 0.7 GFLOP | ≈ 28 ms | ≈ 10 ms | < 20 ms (1 core) |
| 64 tokens | ≈ 2.7 GFLOP | ≈ 113 ms | ≈ 42 ms | < 20 ms (1 core) |

Add 10–20 % for attention, LayerNorm and GELU. NFA-011 (200 short sentences/s) is ≈ 100 sentences/s in scalar
Go. NEON/AVX2 assembler (OFE-03) could bring 2–4× on one core. int8 barely speeds up scalar Go, but halves
memory and model size.

Proposal (ADR-008): set the targets for v0.4 in pure Go to < 40 ms (16 tokens, 1 core), < 15 ms (all cores)
and ≥ 80 sentences/s, or allow assembler and aim for the original targets (D2, D3).
For urbs42, batching and the semantic cache (SEL-030) soften the latency.

TOK-040 (< 20 µs) and IDX-050 (exact search 10,000 × 384 in < 1 ms, ≈ 7.7 MFLOP) appear reachable;
IDX-050 is rather tight and easier with int8 storage.

### B5 – Bit identity and FMA (LP-4, ENC-024, ENC-025)

The Go compiler may fuse `x*y + z` into an FMA on arm64 (among others), but not on amd64. Results are
therefore **not bit-identical between architectures**, but they are between different core counts on the
same architecture, if the reduction order is fixed. Proposal (ADR-002):
- Determinism holds per `GOARCH`; reference tests check with a tolerance (ENC-050), not bit-exactly.
- Parallelize only over independent outputs (row/column blocks, batch elements), never over a shared
  reduction. The result is then independent of `GOMAXPROCS`.
- FMA explicitly via `math.FMA` (float64), or deliberately not; a test that compares the same embedding with
  `GOMAXPROCS=1` and `=N` (bit-exact).

### B6 – Unicode version (TOK-011, TOK-012)

`tokenizers` (Rust) uses its own Unicode tables (crates `unicode-normalization`, `unicode_categories`).
The Go package `unicode` has its own Unicode version. Different versions give different decompositions for newer
characters (emojis, TOK-031). Proposal: the generator under `internal/unicodedata/gen` produces the
NFC/NFD/NFKC/NFKD tables **and** the categories for punctuation and control characters from the Unicode data
of exactly the version the reference uses. Record the version in ADR-004 and in the generator.
The UCD files are downloaded once locally; only the generated Go code is checked in.

### B7 – Test model "a few KB" (ENC-052)

With the real 250k vocabulary, no model is "a few KB" in size. The test model gets its own small vocabulary
(e.g. 500 tokens WordPiece and a small Unigram), 2 layers, dimension 32.
The same Python script produces the reference values for it (with `transformers`, randomly initialized with a
seed, stored as safetensors). That way all unit tests run without a download.

### B8 – Tools in the CI without a dependency in the module (NFA-001, NFA-033, NFA-014)

`staticcheck` and `benchstat` are not library dependencies. They run in the CI via
`go run honnef.co/go/tools/cmd/staticcheck@<version>` or `golang.org/x/perf/cmd/benchstat@<version>`,
**not** through the `tool` directive in `go.mod` (that would create `require` entries). `go.mod` stays without `require`.

Benchmark comparisons on shared CI runners vary strongly. Proposal: `benchstat` with a threshold
(e.g. 10 %, p < 0.05), several runs (`-count=10`), first only as a warning; blocking only once the variance
has been measured or a fixed runner exists.

### B9 – Error types across package boundaries (API-003 vs. LP-6)

`ErrDimensionMismatch` or `ErrCorruptFile` are needed in several packages. A shared public error package would
couple all packages to it (allowed, since it is a leaf package without dependencies).
Proposal (ADR-005): each package exports its own sentinel errors; `embed` re-exports the most important ones as
aliases (`var ErrModelMismatch = index.ErrModelMismatch`). Alternative: a leaf package `gerr`.
Both satisfy `errors.Is`.

---

## 2. Decisions needed

| # | Question | Reference | Needed by | Proposal |
|---|---|---|---|---|
| D1 | ~~New name for `select`~~ | B1 | done | **decided: `pick`** (ADR-001) |
| D2 | Set the performance targets anew after the spike | B4, NFA-010/011 | v0.4 | Measurement available (ADR-008): < 40 ms / < 15 ms / ≥ 80 sentences/s in pure Go |
| D3 | ~~Go assembler for kernels~~ | OFE-03, NFA-004 | done | **decided [E]: pure Go**; target system Mac Studio / Mac mini |
| D4 | ~~Default model~~ | OFE-01 | done | **decided [E]: `multilingual-e5-small`** (ADR-009) |
| D5 | ~~Default index format~~ | OFE-05 | done | **decided [E]: directory with one file per namespace**; one file remains selectable |
| D6 | Matryoshka truncation | OFE-06 | v0.5 | provide as an option in the model package, not the default |
| D7 | Languages for sentence splitting/patterns | OFE-08 | v0.7 | **decided [E] 2026-11-27:** German + English; language as an exchangeable rule table (`match.Language`, v0.7) |
| D8 | NLI model / DeBERTa | OFE-04 | v0.10 | **decided [E] 2026-11-28: mDeBERTa-v3 multilingual** (PAWS-X test F1 0.75 compared with 0.64 for XLM-R-large); the DeBERTa-v2 architecture has to be built in Go |
| D9 | CI platform and model cache | NFA-031 | v0.1 | GitHub Actions, `actions/cache` for `models/`, download via `gopher-embed fetch` (from v0.3) |

OFE-02 (repository name) and OFE-07 (umbrella repository) block nothing; the module path stays
`github.com/breskos/gopher-embed`.

---

## 3. Architecture skeleton

### Directory structure (target v1.0)

```
gopher-embed/
├── tokenize/                 TOK – pipeline, normalizers, pre-tokenizers, model, post-processor
├── encoder/                  ENC – BERT, XLM-R, safetensors, pooling, int8
├── vec/                      ENC-070..072 – vector helpers
├── index/                    IDX – namespaces, filters, brute force, HNSW, persistence
├── pick/                     SEL – scoring, MMR, duplicates, budget pots, cache
├── match/                    MAT – gazetteer (Aho-Corasick), fuzzy, patterns
├── summarize/                SUM – sentence splitting, grouping, TextRank
├── rerank/, nli/             RNK – later
├── embed/                    API – Load, Embedder interface, manifest, error aliases
├── cmd/gopher-embed/         API-020..026 – CLI
├── internal/
│   ├── unicodedata/          generated tables (+ gen/)
│   ├── kernels/              matmul, dot, int8 kernels (+ asm behind build tag, if D3)
│   ├── fileformat/           header, version, checksum, atomic writing (ENC-012, IDX-040/041)
│   ├── safetensors/          parser (ENC-010)
│   └── testcorpus/           loading of the German test corpus
├── testdata/                 test corpus, mini model, compressed reference values
├── scripts/reference/        Python script + requirements.txt with fixed versions (ENC-051)
├── examples/                 classify, kmeans, drift, retrieval (API-031, RNK-020)
└── docs/adr/                 architecture decisions
```

### Dependencies between packages (LP-6)

```
vec, tokenize, match            ← leaves, no model needed
encoder   → vec, internal/*
index     → vec, internal/fileformat          (rebuild IDX-043 via a locally defined interface,
                                                not via import of embed/encoder)
pick      → vec                               (works on candidate lists, SEL-040)
summarize → vec, (pick for MMR, SUM-024)      sentence splitting usable without vec
embed     → tokenize, encoder, vec
cmd       → everything
```

A test (`go list -deps`) ensures that `match`, `tokenize`, `index` and `pick` do not import `encoder`.

### Planned ADRs

| ADR | Topic |
|---|---|
| 001 | Package name instead of `select` (B1) |
| 002 | Determinism, FMA, parallelization (B5) |
| 003 | Candidate models: architecture and tokenizer verified (B2) |
| 004 | Unicode version and table generator (B6) |
| 005 | Error types across package boundaries (B9) |
| 006 | Format of the reference test data |
| 007 | Binary format of the model (ENC-012) and index (IDX-040), shared header |
| 008 | Kernel strategy, spike result, assembler yes/no (D3) |
| 009 | Default model (D4) |
| 010 | HNSW parameters and reproducibility |
| 011 | Tokenizer compatibility decisions (v0.2) |
| 012 | Forward pass without padding, text preparation as in sentence-transformers (v0.3) |
| 013 | int8 for weights only (v0.4) |
| 014 | Vector index: structure, order, file format (v0.5) |
| 015 | Tokenizer loaders and BPE (v0.6.1) |
| 016 | Reuse of working memory, memory mapping (v0.6.1) |
| 017 | Name and pattern recognition (v0.7) |
| 018 | Sentence splitting, grouping and extractive summary (v0.8) |
| 010 | HNSW parameters, graph persistence, mapping (v0.9) — see ADR-010 (deviation from IDX-042) |
| 019 | DeBERTa-v2 forward pass and classification head (v0.10) |

---

## 4. Milestones

General acceptance of every milestone (definition of done):
- `go build ./...` for linux/amd64, linux/arm64, darwin/arm64, windows/amd64, linux/386 (NFA-003)
- `go test -race ./...`, `go vet`, `staticcheck`, `gofmt -l` without findings (NFA-022, NFA-033)
- Coverage of the new core packages ≥ 85 % (NFA-030)
- Fuzz targets for every new loader/parser, in the CI with a short `-fuzztime` (NFA-021)
- `Example…` functions for every new package (NFA-032)
- Benchmarks for new hot paths (NFA-014); results in `docs/performance.md`
- README and CHANGELOG updated, tag `v0.x.0` (NFA-042)
- Requirement IDs in test names and comments (`// TOK-030`)

### v0.1 – Foundation

Goal: skeleton, CI, `vec`, reference pipeline, test corpus, clarification of the findings.

| # | Work package | IDs |
|---|---|---|
| 1.1 | Load the candidate models locally, evaluate `config.json`/`tokenizer.json`: architecture, normalizer, pre-tokenizer, post-processor per model → list of the components that are strictly needed | B2, B3, ADR-003 |
| 1.2 | ADR-001 (package name), ADR-002 (determinism), ADR-005 (errors) | B1, B5, B9 |
| 1.3 | Directory structure, `doc.go` per package, README table adjusted | LP-6 |
| 1.4 | CI: matrix build incl. 386, `test -race`, vet, staticcheck, gofmt, fuzz (short), benchmarks with benchstat (warning), coverage report | NFA-003, 014, 021, 022, 030, 033 |
| 1.5 | Package `vec`: Dot, Cosine, Norm, Normalize, Mean, WeightedMean, Centroid, Medoid, Distance; f32↔f64 with target buffer; int8 per vector | ENC-070–072 |
| 1.6 | `internal/kernels`: Dot with several accumulators, blocked MatMul, parallelization over output blocks; **spike**: measure GFLOP/s on the M1 | ENC-025, B4 |
| 1.7 | `scripts/reference/`: Python script with fixed versions (`tokenizers`, `transformers`, `sentence-transformers`, `torch`), produces tokenizer and embedding references; define the format (ADR-006, e.g. JSON.gz for tokens, float32-LE binary.gz + JSON metadata for vectors) | ENC-051, TOK-030 |
| 1.8 | German test corpus per TOK-031 (all named cases) plus sentence pairs for ENC-053 | TOK-031, ENC-053 |
| 1.9 | Mini test model (BERT, small vocabulary, 2 layers, d=32) with reference values generated and checked in | ENC-052, B7 |
| 1.10 | `internal/fileformat`: magic, version, length, CRC/SHA-256, atomic writing (temp + fsync + rename, Windows special case) | IDX-041, ENC-012 |

Acceptance: CI green; `vec` fully tested; spike numbers and proposal for D2/D3 available;
reference data for the mini model checked in.

**Status v0.1 (2026-11-26):**

| # | Status |
|---|---|
| 1.1 | done (ADR-003) |
| 1.2 | done: ADR-001, 002, 005 |
| 1.3 | done: packages with `doc.go`, CLI skeleton `gopher-embed version` |
| 1.4 | workflow `.github/workflows/ci.yml` written, not yet run on GitHub |
| 1.5 | done: `vec`, coverage 99 % |
| 1.6 | done: `internal/kernels`, measurement in ADR-008 |
| 1.7 | done: tokenizer and embedding references generated for both candidates, reproducible, Go loader in `internal/testcorpus` (ADR-006) |
| 1.8 | done: `testdata/de/corpus.jsonl` (47 cases), `similarity.jsonl` (16 triples) |
| 1.9 | done: `testdata/tinymodel` (BERT, 2 layers, d=32, float16, 74 KB) with WordPiece and Unigram tokenizer |
| 1.10 | done: `internal/fileformat` (ADR-007), fuzz test |

### v0.2 – Tokenizer

Goal: exact agreement with `tokenizers` for all candidate models.

| # | Work package | IDs |
|---|---|---|
| 2.1 | `internal/unicodedata` with generator (NFC/NFD/NFKC/NFKD, categories) | TOK-011, B6 |
| 2.2 | JSON loader for `tokenizer.json`; unknown components → error naming them | TOK-001 |
| 2.3 | Normalizers: NFC/NFD/NFKC, Lowercase, StripAccents, BertNormalizer, Replace, Prepend, Sequence, **Precompiled** | TOK-011, B3 |
| 2.4 | Pre-tokenizers: BertPreTokenizer, Whitespace, WhitespaceSplit, Punctuation, Metaspace, Sequence | TOK-012 |
| 2.5 | Model **Unigram** (Viterbi) first, then WordPiece | TOK-013, B2 |
| 2.6 | Post-processors: TemplateProcessing, BertProcessing, RobertaProcessing; token type IDs | TOK-015 |
| 2.7 | Output with byte/rune offsets, truncation, sentence pairs (`longest_first`), batch with padding, `Count`, `Decode` | TOK-020–025 |
| 2.8 | Invalid UTF-8: behavior as in the reference, documented | TOK-032 |
| 2.9 | Reference tests for all candidates (tokenizer files are small enough for `testdata/`, check the license) | TOK-030 |
| 2.10 | Fuzz (loading, encoding), race test in parallel, benchmark 20 µs/0 allocations | TOK-033, 040, 041 |
| 2.11 | SHOULD: `vocab.txt` / `sentencepiece.bpe.model` loader; BPE | TOK-002, TOK-014 |

Acceptance: IDs and offsets exactly equal for 100 % of the corpus for all candidate models.

**Status v0.2 (2026-11-26):**

| # | Status |
|---|---|
| 2.1 | done: generator, Unicode 16.0, grapheme and normalization conformance tests fully green (ADR-004) |
| 2.2 | done: loader with clear errors for unsupported components |
| 2.3 | done, including `Precompiled` (TOK-011 extended, B3) |
| 2.4 | done |
| 2.5 | done: Unigram and WordPiece |
| 2.6 | done (RobertaProcessing without `trim_offsets`) |
| 2.7 | done: offsets, truncation, pairs, padding, `Count`, `Decode` |
| 2.8 | done (ADR-011) |
| 2.9 | done: both candidates, mini tokenizer and 5 synthetic tokenizers match exactly; CI job `reference` downloads the files |
| 2.10 | done: fuzz, race, benchmark. Short sentence ≈ 14 µs (target 20 µs reached); allocations 139 → 76 (v0.6.1, ADR-016), remaining ones are proportional to the output |
| 2.11 | done (v0.6.1, ADR-015): `vocab.txt` and `sentencepiece.bpe.model` loaders (`tokenize.LoadDir`), BPE with ByteLevel; exactly equal to transformers/tokenizers, also for the real e5 SentencePiece model and GPT-2 |

Note: invalid UTF-8 is replaced per byte by U+FFFD as in Python, not as with `strings.ToValidUTF8` (ADR-006).
Risk: offsets after `Precompiled` normalization (alignment original ↔ normalized) are error-prone;
test early.

### v0.3 – Encoder float32 and overall API

Goal: one candidate model delivers embeddings with cosine ≥ 0.9999 to the reference. urbs42 can start.

| # | Work package | IDs |
|---|---|---|
| 3.1 | `internal/safetensors`: header parser, f32/f16/bf16 → f32, fuzz | ENC-010 |
| 3.2 | `config.json` loader with validation (activations gelu/gelu_new/relu, eps, …) | ENC-003 |
| 3.3 | Tensor validation: missing/surplus with names, shapes, NaN/Inf | ENC-011 |
| 3.4 | BERT forward pass (embeddings, LayerNorm, MHA with mask, FFN, residual) | ENC-001, ENC-020 |
| 3.5 | Pooling (mean, CLS, from `1_Pooling/config.json`), L2 normalization | ENC-021, 022 |
| 3.6 | Batch with length sorting, order preserved; `context.Context` between layers; test single = in batch | ENC-020, 023, 026 |
| 3.7 | Long texts: truncation or overlapping sections (individually / averaged) | ENC-027 |
| 3.8 | XLM-R architecture (position IDs from `padding_idx+1`) | ENC-002 |
| 3.9 | Manifest format, checksums, roles/prefixes; `embed.Load`, `Embed`, `EmbedOne`, `Embedder` interface, `ModelID`, `slog` | API-001–005, 010–013, ENC-030 |
| 3.10 | CLI skeleton (`flag`), `fetch` (net/http, revision fixed, creates manifest), `embed` (JSON lines) | API-020, 022, LP-7 |
| 3.11 | Reference tests ENC-050 in the CI with cached models; ENC-053 plausibility test | ENC-050, 053, NFA-031 |
| 3.12 | Guide "Prepare a model" | NFA-041 |

Acceptance: cosine ≥ 0.9999 and max. deviation < 1e-4 for at least one candidate model;
`GOMAXPROCS=1` vs. `N` bit-identical.

**Status v0.3 (2026-11-26):**

| # | Status |
|---|---|
| 3.1 | done: `internal/safetensors` (F32/F16/BF16/F64), fuzz test |
| 3.2 | done |
| 3.3 | done: missing, surplus and wrongly shaped tensors with names; NaN/Inf; prefixes `bert.`/`roberta.` |
| 3.4 | done, without padding (ADR-012) |
| 3.5 | done: mean, cls, max, mean_sqrt_len, normalize |
| 3.6 | done: single = batch bit-identical, worker count irrelevant, cancellation between layers |
| 3.7 | done: truncation or overlapping windows (`embed.LongText`, `EmbedChunks`) |
| 3.8 | done, checked with mini XLM-R (BF16, CLS, normalize, gelu_new) |
| 3.9 | done: `embed.Load`, `Embed`, `EmbedOne`, `Embedder`, manifest with SHA-256, roles and prefixes, `slog` |
| 3.10 | done: `fetch` (really tested against Hugging Face), `embed`, additionally `manifest` |
| 3.11 | done: e5 max. deviation 2.5·10⁻⁷, paraphrase 6.3·10⁻⁷; ENC-053 16/16 for both; CI job `reference` downloads the models |
| 3.12 | done (v0.6.1): guide [`guide-model.md`](guide-model.md) |

Measured (M1, e5-small, one short sentence with 11 tokens): 43 ms on one core, 17 ms on all cores;
batch: 24 sentences/s on one core, 58 sentences/s on all. Optimization follows in v0.4.

### v0.4 – Fast

| # | Work package | IDs |
|---|---|---|
| 4.1 | int8: linear layers (scale per output channel), dynamic activation quantization per row, int32 accumulation | ENC-040 |
| 4.2 | int8 embedding table | ENC-041 |
| 4.3 | Binary format for quantized models (via `internal/fileformat`) | ENC-012 |
| 4.4 | CLI `quantize` with quality report (mean ≥ 0.99, minimum ≥ 0.97, Recall@10 Δ ≤ 2 pp) | ENC-042, 043, API-021 |
| 4.5 | Kernel optimization in pure Go (D3 decided): parallelization over rows and columns, throughput on many cores (Mac Studio / Mac mini) | ENC-025 |
| 4.6 | Allocation-free reuse (working buffer pool per encoder) | NFA-013 |
| 4.7 | CLI `bench`; measure performance targets and fix them in `docs/performance.md` + NFA | API-024, NFA-010–012 |
| 4.8 | Model comparison on ENC-053, decision D4 (ADR-009) | OFE-01 |
| 4.9 | SHOULD: memory mapping (`syscall.Mmap` on Unix, fallback to reading; Windows/386 fallback) | ENC-013 |

Acceptance: int8 quality limits met; memory int8-small < 200 MB; performance values fixed.

**Status v0.4 (2026-11-27):**

| # | Status |
|---|---|
| 4.1 | done, as weight quantization (ADR-013, ENC-040 adjusted) |
| 4.2 | done: embedding table int8 with scale per token |
| 4.3 | done: `model.gemb` (ADR-007/013), deterministic, checksum |
| 4.4 | done: `gopher-embed quantize` with report; e5 mean cosine 0.99987, min. 0.99906, Recall@10 loss 1.3 pp |
| 4.5 | done in pure Go (D3): split by rows and columns, row steps in parallel; throughput 58 → 122 sentences/s |
| 4.6 | done (v0.6.1, ADR-016): working memory per encoder reused; in steady state only result + constant share (32-sentence batch 9.2 MB → 0.6 MB per call); index search independent of index size; both secured by tests |
| 4.7 | done: `gopher-embed bench`, targets fixed (`docs/performance.md`) |
| 4.8 | done: default model `multilingual-e5-small` (OFE-01 [E], ADR-009), `gopher-embed fetch` without argument loads it |
| 4.9 | done (v0.6.1, ADR-016): `model.gemb` mapped on macOS/Linux/BSD, otherwise read; tensors are views instead of copies. e5 int8 loads in 29 instead of 70–93 ms, Go heap 1 instead of 114 MB |

### v0.5 – Index

| # | Work package | IDs |
|---|---|---|
| 5.1 | Data model: entries, typed metadata, namespaces, model identifier + dimension | IDX-001–005 |
| 5.2 | CRUD, iteration, delete/copy/rename namespace | IDX-010, 014 |
| 5.3 | Exact search, top-k with heap, minimum similarity, multi-namespace, batch search in parallel | IDX-011, 013, 020 |
| 5.4 | Filter AST (=, ≠, <, ≤, >, ≥, in, tag, and/or/not), evaluated during the search | IDX-012 |
| 5.5 | Concurrency: RWMutex per namespace or copy-on-write segments; race tests | IDX-015 |
| 5.6 | float32/int8 storage with optional f32 re-scoring; deletion marks + compaction | IDX-030, 031 |
| 5.7 | Persistence: file per index and directory per namespace, deterministic, atomic, checksum, fuzz | IDX-040–042, 044, D5 |
| 5.8 | Rebuild from (ID, text, metadata) + embedder, progress, cancellation | IDX-043 |
| 5.9 | CLI `search`, `inspect`; guide "Use the index" | API-023, 026, NFA-041 |
| 5.10 | Benchmark 10,000 × 384 < 1 ms, loading 100,000 < 200 ms | IDX-050 |

**Status v0.5 (2026-11-27):**

| # | Status |
|---|---|
| 5.1 | done: six metadata types, namespaces, model identifier and dimension (ADR-014) |
| 5.2 | done: upsert, delete, get, len, range, delete/copy/rename namespaces |
| 5.3 | done: exact search with fixed order, minimum similarity, several namespaces, batch search in parallel |
| 5.4 | done: filter expressions evaluated during the search |
| 5.5 | done: RWMutex, race test with concurrent reads and writes |
| 5.6 | done: int8 with optional float32 re-scoring (Recall@10 0.93 and 1.0 on random data), deletion marks, compaction |
| 5.7 | done: file and directory (only changed parts), atomic, deterministic, fuzz test |
| 5.8 | done: `index.Rebuild` with progress and cancellation; `embed.Model` is `index.Encoder` |
| 5.9 | done: CLI `index`, `search`, `inspect` |
| 5.10 | done: search 10,000 × 384 in 0.38 ms, loading 100,000 in 196 ms (float32) / 126 ms (int8) |

OFE-05 decided [E]: the default is the directory with one file per namespace (`SaveDir`, CLI `index` without flag); one file (`Save`, CLI `-file`) remains selectable.

Note: v0.5 depends only on `vec` and `internal/fileformat` and can be developed **in parallel with v0.2–v0.4**
(test vectors random with a seed).

### v0.6 – Selection (`pick`)

| # | Work package | IDs |
|---|---|---|
| 6.1 | Candidate type independent of the index; scoring rel/recency/importance with weights, min-max or fixed scale, metadata names configurable, explanation | SEL-001–005, 040 |
| 6.2 | MMR (λ), near-duplicates (threshold, the more important/newer one stays) | SEL-010, 011 |
| 6.3 | Budget with `func(string) int`, several pots with carry-over of the remaining budget, sorting | SEL-020–022 |
| 6.4 | Semantic cache: key metadata, threshold, LRU, age in simulation time, metrics | SEL-030–033 |
| 6.5 | Determinism: ties → ID; guide "Retrieval for LLM prompts" | SEL-041, NFA-041 |

**Status v0.6 (2026-11-27):**

| # | Status |
|---|---|
| 6.1 | done: `pick.Candidate` independent of the index, `Scorer` with weights, half-life, min-max or fixed scale, fields by name, explanation per entry |
| 6.2 | done: `MMR`, `RemoveDuplicates` with rule (score, more important, newer) |
| 6.3 | done: `Fill` with pots, carry-over of the remaining budget, output by score or chronologically |
| 6.4 | done: `Cache` with scope (`Scope`), threshold, LRU, age in simulation time, hit rate and savings |
| 6.5 | done: ties by ID; guide `docs/guide-retrieval.md` |

Chain of scoring, duplicates, MMR and budget for 200 candidates with 384 dimensions: 4.8 ms (M1, one call).

Also parallelizable (depends only on `vec`).

### v0.7 – Names and patterns (`match`)

| # | Work package | IDs |
|---|---|---|
| 7.1 | Gazetteer + Aho-Corasick over normalized text, offset mapping back to the original (byte/rune) | MAT-001, 002 |
| 7.2 | German normalization (case, ä/ae, ß/ss, hyphens/spaces), word boundaries | MAT-003, 004 |
| 7.3 | Inflection (genitive s, apostrophe, configurable endings), overlap resolution, ambiguity | MAT-005–007 |
| 7.4 | Run-time changes: immutable automaton + atomic swap (`atomic.Pointer`) | MAT-008 |
| 7.5 | Patterns: phone (configurable), money (cents), time (minutes, all readings), date relative to reference date, numbers/number words; custom patterns | MAT-020–022 |
| 7.6 | SHOULD: Damerau-Levenshtein with length threshold, marked fuzzy hits; MAY: Kölner Phonetik | MAT-010–012 |
| 7.7 | Corpus, fuzz, benchmark < 10 µs | MAT-031, 032 |

Independent of all other packages; can run in parallel at any time.

**Status v0.7 (2026-11-27):**

| # | Status |
|---|---|
| 7.1 | done: `Gazetteer` with entries (ID, type, main form, variants), Aho-Corasick over the bytes of the folded text, byte and rune offsets into the original (ADR-017) |
| 7.2 | done: case, ä/ae, ö/oe, ü/ue, ß/ss, further accents (é/e, also when written decomposed), hyphens and spaces; word boundaries |
| 7.3 | done: endings from the language table ("Leas", "Lea's", "Jonas'"); types in `Declined` are inflected like place names ("zum Goldenen Hirschen"); longest match, then exact, then uninflected, then `TypeOrder`; all candidates on ambiguity |
| 7.4 | done: immutable state behind `atomic.Pointer`; changes rebuild and swap |
| 7.5 | done: `Extractor` with phone (format replaceable, also by regular expression), money in cents with number words, time with all readings, date relative to the reference date, numbers; custom patterns; German and English as language tables (OFE-08) |
| 7.6 | done: Damerau-Levenshtein with length threshold (adjustable), distance in the match; Kölner Phonetik (`ColognePhonetic`, option `Phonetic`) |
| 7.7 | done: corpus `testdata/match` (28 sentences), fuzz tests, comparison of fuzzy search with brute force; 1,000 entries, 30 words: 7.3 µs (M1) |

### v0.8 – Condense (`summarize`)

| # | Work package | IDs |
|---|---|---|
| 8.1 | German sentence splitting with offsets; abbreviations (extensible), ordinal numbers, date, time, decimals, ellipses, direct speech; SHOULD English | SUM-001–003, D7 |
| 8.2 | Threshold-based grouping (deterministic), SHOULD average linkage | SUM-010, 011 |
| 8.3 | Per group: members, centroid, medoid, internal similarity | SUM-012 |
| 8.4 | TextRank on the similarity graph, limit by count/budget, original order, SHOULD weighting and MMR | SUM-020–024 |
| 8.5 | `examples/`: classify, kmeans, drift with gopher-learn (own `go.mod` in the example folder, so that the main module stays dependency-free) | SUM-013, API-031, RNK-020 |
| 8.6 | MAY: topic words (TF-IDF, stop words) | SUM-030 |

Note: examples with gopher-learn need a **separate module** (`examples/go.mod`), otherwise gopher-learn would end up in the
`require` of the main module (conflict with NFA-001/API-030).

### v0.9 – Large

| # | Work package | IDs |
|---|---|---|
| 9.1 | HNSW (M, efConstruction, efSearch, seed), deterministic build (sequential insertion or fixed order) | IDX-021, ADR-010 |
| 9.2 | Automatic switch from a threshold (default 5,000), API transparent | IDX-020, 023 |
| 9.3 | Recall@10 ≥ 0.95 at 100,000 × 384, search < 1 ms | IDX-022, 050 |
| 9.4 | HNSW with filters during the search, deletion marks, compaction, persistence of the graph | IDX-012, 031, 040 |
| 9.5 | Memory mapping for the index (the model has been mapped since v0.6.1, ADR-016) | ENC-013 |

### v0.10 – More accurate (`rerank`, `nli`)

After decision D8 (mDeBERTa-v3, DeBERTa-v2 architecture, ADR-019). Classification head on DeBERTa-v2 and BERT/XLM-R,
sentence pairs (TOK-022), reference tests against `CrossEncoder` (RNK-001–003), NLI probabilities (RNK-010–013).

**Status v0.9 (2026-11-27):**

| # | Status |
|---|---|
| 9.1 | done: HNSW (M, EfConstruction, EfSearch, Seed), sequential build with PCG seed (ADR-010) |
| 9.2 | done: automatic switch from 5,000 entries per namespace, API unchanged |
| 9.3 | done: Recall@10 = 1.000 on clustered 100,000 × 384, search 0.58 ms with EfSearch 24 (IDX-050 met, ADR-010) |
| 9.4 | done: graph stored with format v2, filters and deletion marks in the search; deviation from IDX-042 for namespaces with graph (ADR-010) |
| 9.5 | done: `LoadOptions.Map`, column blocks aligned, copy on changes |

**Status v0.10 (done):**

| # | Status |
|---|---|
| 10.1 | done: DeBERTa-v2 architecture in the encoder (disentangled attention c2p/p2c, logarithmic position buckets, pooler and classifier), `Model.Classify`, `Labels`, `Softmax` (ADR-019). mDeBERTa-v3 (D8) reproduces the transformers logits on the PAWS-X pairs within 1e-4; the tokenizer needed no addition |
| 10.2 | done: XLM-R classification head and `rerank` with two pinned models, logits checked against transformers (ADR-021). BERT cross-encoders are not supported |
| 10.3 | done: package `nli` with premise/hypothesis and probabilities (ADR-020) |

### v1.0 – Stable API

API review of all packages, format versions frozen (NFA-043), guides complete (NFA-040/041),
performance table in the README, coverage ≥ 85 %, no open MUST requirements.

---

## 5. Parallel work streams

```
v0.1 Foundation ──┬── v0.2 Tokenizer ── v0.3 Encoder f32 ── v0.4 Fast ──┐
                  ├── v0.5 Index ──────────────────────────────────────────┼── v0.9 HNSW
                  ├── v0.6 pick ───────────────────────────────────────────┤
                  ├── v0.7 match ──────────────────────────────────────────┤
                  └── v0.8 summarize (sentence splitting at once; TextRank with vec)┴── v0.10 ── v1.0
```

The critical path is tokenizer → encoder → int8. Index, selection, name recognition and sentence splitting
depend only on `vec` and can be developed in parallel from the start. Version numbers stay in roadmap order;
packages that finish in parallel are published with the next tag.

---

## 6. Test strategy and test data

| Level | Content | Location |
|---|---|---|
| Unit | every pipeline stage, every kernel, every filter | `*_test.go` |
| Reference | tokenizer exact, encoder with tolerance | `testdata/reference/`, CI with model cache |
| Mini model | complete encoder path without download | `testdata/tinymodel/` |
| Properties | single = batch, `GOMAXPROCS` 1 = N, save→load = identity, deterministic file | tests per package |
| Fuzz | all loaders/parsers, encoding, patterns | `Fuzz…` |
| Race | tokenizer, encoder, index, gazetteer, cache | `go test -race` |
| Benchmark | all hot paths, comparison with the main branch | `Benchmark…`, benchstat |
| Plausibility German | ENC-053 sentence pairs per model | `testdata/de/` |

Reference data: Python runs only locally, once (`scripts/reference/`, `requirements.txt` with fixed
versions, the script writes the versions into its output). Large models are never checked in (`.gitignore`
covers `/models/`); tokenizer files only if their license allows it (otherwise also in the CI cache).

---

## 7. Risks

| Risk | Effect | Countermeasure |
|---|---|---|
| Performance targets unreachable (B4) | Disappointed expectations at urbs42 | Spike in v0.1, set targets anew, assembler (D3), batching/cache in the consumer |
| Tokenizer edge cases (Precompiled, offsets, Unicode version) | Unnoticed worse embeddings | Reference tests with a large, deliberately nasty corpus; fix the Unicode version |
| Memory > 200 MB with a 250k vocabulary | NFA-012 missed | int8 embedding table (ENC-041), memory mapping |
| Determinism across architectures | Different indexes per platform | Tolerance-based tests, documentation in ADR-002; model identifier includes quantization |
| Unstable benchmark CI | False alarms | benchstat with significance, first only a warning |
| Model licenses | Legal uncertainty | License in the manifest (API-011), no distribution of weights |
| Hugging Face downloads in the CI | Flakiness, rate limits | Cache with a fixed revision as the key |

---

## 8. Next concrete steps

1. Confirm D9 (GitHub Actions). D1 is decided (`pick`).
2. Work package 1.1: check the candidate models, write ADR-003 (confirm or refute B2/B3).
3. Set up the skeleton (1.3) and CI (1.4), so that every further step is checked immediately.
4. `vec` (1.5) and kernel spike (1.6) – spike result to the client for D2/D3.
5. Reference script, test corpus, mini model (1.7–1.9).
6. Then start v0.2 (Unigram first) and, in parallel, v0.5 (index).
