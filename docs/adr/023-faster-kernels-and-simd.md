# ADR-023: Blocked attention, float32 functions and optional SIMD kernels

Status: accepted (2026-12-22)

## Context

A profile of v0.10.0 showed that long texts spend about 40 % of the time
outside the matrix kernels: attention computed one token pair at a time, with
`math.Exp` in float64, and GELU called `math.Erf`. The matrix kernel itself
runs at about 31 GFLOP/s per core on an M4, close to the limit of scalar Go
(ADR-008). OFE-03 excludes assembly.

Go 1.27 has the experimental packages `simd` and `simd/archsimd` with arm64
support. They are Go code and part of the standard library, but exist only
when the program is built with `GOEXPERIMENT=simd`, and the Go 1
compatibility promise does not cover them.

## Decision

- **Blocked attention.** Every head is copied into contiguous matrices. Scores
  (Q·Kᵀ) and results (P·V) are products with the same tiled kernel as the
  linear layers, in blocks of 32 query rows, so the memory for scores grows
  linearly with the text length. A block is the unit of parallel work; before,
  it was a whole head. The c2p and p2c terms of DeBERTa-v2 use the same kernel
  on the contiguous range of position rows a block needs.
- **float32 functions.** Softmax uses a polynomial exponential (relative error
  below 2e-7). GELU, exact and tanh, uses a table of cubic segments (error
  below 3e-7).
- **SIMD kernels are optional.** `internal/kernels/simd_arm64.go` is built only
  with `GOEXPERIMENT=simd`, Go 1.27 or later and arm64. Everyone else gets the
  pure Go kernels; nothing changes for Go 1.24. This keeps OFE-03: no
  assembly. The build tag is limited to arm64, the target system.
- **Same results.** Each vector lane does what one accumulator of the pure Go
  kernel does, in the same order. On arm64 the encoder is therefore
  bit-identical with and without SIMD (tested). Where the compiler could fuse
  operations differently, explicit float32 conversions prevent it.
- **Exception `Dot`:** the SIMD variant uses 16 accumulators instead of four,
  so similarities can differ in the last bits. Graphs of the approximate search
  built with and without SIMD may differ. This extends ADR-002: determinism
  holds per `GOARCH` and build configuration.

## Measurements

Apple M4 (4 performance and 6 efficiency cores), Go 1.27.4, median of three
alternating runs. Random weights in the shape of the models; speed depends on
the shape only (`BenchmarkForward`).

| One text | cores | v0.10.0 | pure Go | SIMD |
|---|---|---|---|---|
| e5-small shape, 16 tokens | 1 | 28.3 ms | 25.0 ms (1.1×) | 11.7 ms (2.4×) |
| 128 tokens | 1 | 269 ms | 207 ms (1.3×) | 82 ms (3.3×) |
| 512 tokens | 1 | 1762 ms | 1013 ms (1.7×) | 385 ms (4.6×) |
| 16 tokens | all | 11.3 ms | 8.9 ms (1.3×) | 5.3 ms (2.1×) |
| 128 tokens | all | 63 ms | 49 ms (1.3×) | 24 ms (2.6×) |
| 512 tokens | all | 395 ms | 214 ms (1.9×) | 88 ms (4.5×) |
| int8, 128 tokens | all | 69 ms | 54 ms (1.3×) | 24 ms (2.9×) |
| DeBERTa, 3 layers × 768, 512 tokens | all | 329 ms | 215 ms (1.5×) | 92 ms (3.6×) |
| Exact search, 10,000 × 384, float32 | all | 0.078 ms | 0.075 ms (1.0×) | 0.039 ms (2.0×) |

Embeddings of the new and the released version differ by at most 8e-8 per
component on random BERT and DeBERTa models with up to 512 tokens. The five real
models match their reference values in CI (amd64, pure Go). The SIMD build is tested
with small and random models only.

Tried and dropped: 16 accumulators in the pure Go `Dot` (up to 50 % slower,
too few registers), and a minimum amount of work per goroutine (no effect
beyond the noise).

## Consequences

- Embeddings change in the last bits compared with v0.10.0, within ENC-050. The
  model ID stays the same (ADR-002) and indexes need no rebuild.
- An application opts in with `GOEXPERIMENT=simd go build`. A later Go version
  may change the packages; then the build with the experiment can fail until
  this file is adapted. The default build is not affected.
- CI tests the SIMD build on an arm64 runner with Go 1.27.
- amd64 has no SIMD kernels.
