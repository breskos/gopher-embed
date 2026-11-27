# ADR-008: Kernel strategy – results of the v0.1 spike

Status: accepted (2026-11-26); OFE-03 decided 2026-11-27: pure Go

## Context

The execution plan (B4) estimated that pure Go reaches 5–10 GFLOP/s on one
core, which would miss NFA-010 (< 20 ms per sentence) by far. The spike
measures it.

## Measurement

Apple M1 (4 performance + 4 efficiency cores), Go 1.27.4, darwin/arm64,
`go test -bench . ./internal/kernels/`. Matrix shapes of one layer of a
384-dimensional MiniLM-L12 model (e5-small).

| Shape (tokens × out × in) | naive loop | 4×4 tile, 1 core | 4×4 tile, all cores |
|---|---|---|---|
| 16 × 384 × 384 | 1.7 GFLOP/s | 23.8 GFLOP/s | 52 GFLOP/s |
| 16 × 1536 × 384 | 1.7 | 23.8 | 75 |
| 16 × 384 × 1536 | 1.6 | 24.7 | 56 |
| 64 × 384 × 384 | 1.7 | 23.8 | 64 |
| 64 × 1536 × 384 | 1.7 | 23.5 | 84 |
| 64 × 384 × 1536 | 1.6 | 24.3 | 72 |

The 4×4 register tile reaches about 24 GFLOP/s on one core, close to the
scalar FMA peak of the M1 (4 FMA pipes × 2 FLOP × 3.2 GHz ≈ 25.6 GFLOP/s).
The Go compiler fuses the multiply-adds on arm64 (ADR-002).

## Consequences for the targets

A 12-layer 384 model needs about 42 MFLOP per token for the linear layers.

| Sentence | FLOP | 1 core (24 GFLOP/s) | all cores (~65 GFLOP/s) | NFA-010 target |
|---|---|---|---|---|
| 16 tokens | 0.67 G | ≈ 28 ms | ≈ 10 ms | < 20 ms (1 core) |
| 64 tokens | 2.7 G | ≈ 113 ms | ≈ 42 ms | < 20 ms (1 core) |

Plus attention, LayerNorm and GELU, estimated at 10–20 % more.

- NFA-010 (< 20 ms, ≤ 64 tokens, one core) is not reachable in scalar Go.
  Typical short sentences (≈ 16 tokens) land at ≈ 30 ms on one core and
  ≈ 10 ms with all cores.
- NFA-011 (200 short sentences/s, all cores): ≈ 100 sentences/s at 16 tokens
  in scalar Go.
- NEON (arm64) or AVX2 (amd64) assembly with 4–8 floats per instruction could
  give 2–4× more on one core. That is OFE-03 / D3.
- int8 does not speed up scalar Go much; it halves memory traffic and model
  size. Real int8 speedups need SDOT (arm64) or VPMADDUBSW/VNNI (amd64)
  assembly.

## Decision

- Pure Go 4×4 tiles are the baseline kernel (`internal/kernels`).
- **No assembly (client decision, 2026-11-27).** The target system is a Mac
  Studio or Mac mini with many Apple Silicon cores, so v0.4 optimizes
  multi-core throughput in pure Go instead of single-core latency.
- Proposed targets for v0.4 in pure Go: < 40 ms for a 16-token sentence on
  one core, < 15 ms with all cores; ≥ 80 short sentences/s throughput.
  They are measured and fixed at the end of v0.4 (D2).
