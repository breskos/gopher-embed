# 09 – Non-functional requirements

## Technology

**NFA-001 MUST [E]** Go, no dependencies outside the standard library, no cgo (LP-1).

**NFA-002 MUST [V]** Minimum Go version 1.24 (as gopher-learn).

**NFA-003 MUST [V]** Runs on linux/amd64, linux/arm64, darwin/arm64, windows/amd64. The CI additionally builds
for 32-bit, so that no assumptions about word size creep in.

**NFA-004 SHOULD [V]** Optimized kernels for amd64 and arm64 may use Go assembler, only behind a pure Go variant
with an identical result within the tolerance, and with a build tag to switch it off.

## Performance (targets, measured and fixed in the respective milestone)

**NFA-010 SHOULD [V]** One sentence (≤ 64 tokens) with a 384-dimensional small model in int8:
under 20 ms on one core of an Apple M1.
*Fixed in v0.4 (pure Go, OFE-03):* short sentence ≤ 50 ms on one core, ≤ 20 ms on all cores of an M1;
measured 45.8 / 18.0 ms (`docs/performance.md`).

**NFA-011 SHOULD [V]** Throughput with all cores: at least 200 short sentences per second on an Apple M1.
*Fixed in v0.4:* ≥ 100 sentences/s on an M1 with 8 cores; measured 110 (int8) and 122 (float32).

**NFA-012 SHOULD [V]** Memory: small model in int8 under 200 MB in RAM.

**NFA-013 MUST [V]** Reused encoders and searches allocate nothing, or only a constant amount, in steady state.
*Implemented in v0.6.1 (ADR-016):* in steady state, encoder and index search allocate only their result and a
constant share (tests `TestEmbedSteadyStateAllocations`, `TestSearchAllocationsIndependentOfSize`). The tokenizer
allocates in proportion to its output.

**NFA-014 MUST [V]** Benchmarks for tokenizer, encoder, index, selection and name recognition; every pull request
is measured against the main branch and fails on regressions beyond a threshold.

## Robustness

**NFA-020 MUST [V]** No panic on faulty input or files; errors are returned.

**NFA-021 MUST [V]** Fuzz tests for all loaders and parsers (tokenizer.json, safetensors, model format,
index format, patterns).

**NFA-022 MUST [V]** Race tests (`go test -race`) for all concurrent parts in the CI.

## Tests and quality

**NFA-030 MUST [V]** Test coverage of the core packages at least 85 %.

**NFA-031 MUST [V]** Reference tests (TOK-030, ENC-050) run in the CI; large model files are cached, not checked in.

**NFA-032 MUST [V]** Executable examples (`Example…`) for every package on pkg.go.dev.

**NFA-033 MUST [V]** `go vet`, `staticcheck` and `gofmt` without findings.

## Documentation and publication

**NFA-040 MUST [V]** README in English with quick start, package overview, performance table and limits.

**NFA-041 MUST [V]** Guides: preparing a model, using the index, retrieval for LLM prompts, interplay with
gopher-learn.

**NFA-042 MUST [V]** Semantic versioning; until v1.0.0 minor versions may break the API, with notes in the CHANGELOG.

**NFA-043 MUST [V]** Versioned file formats; older formats stay readable or there is a conversion tool.

**NFA-044 SHOULD [V]** License Apache-2.0 (as gopher-learn). Model licenses are recorded in the manifest and named
in the documentation; models are not distributed with the library.
