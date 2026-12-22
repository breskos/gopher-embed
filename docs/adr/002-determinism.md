# ADR-002: Determinism and parallelism

Status: accepted (2026-11-26)

## Context

LP-4 and ENC-024 require bit-identical results for the same input, model and
configuration, independent of the number of CPU cores. ENC-025 asks for fast
kernels with several accumulators and FMA.

The Go specification allows the compiler to fuse `x*y + z` into one fused
multiply-add on some architectures (arm64, ppc64le, s390x, riscv64), but not
on amd64. Fused and unfused results differ in the last bits.

## Decision

1. Every output element of a kernel is computed by exactly one goroutine with
   a fixed summation order. Work is split by output blocks (rows, columns,
   batch elements), never by a shared reduction. Results therefore do not
   depend on `GOMAXPROCS` or the worker count.
2. Determinism is guaranteed per `GOARCH` (and, since ADR-023, per build
   configuration: with or without `GOEXPERIMENT=simd`). Across architectures results agree
   within the tolerances of ENC-050, not bit for bit.
3. Tests compare kernels with different worker counts bit for bit
   (`internal/kernels`, `TestMatMulTransB`). Reference tests against Python
   use tolerances.
4. Random choices (HNSW, IDX-021) always take an explicit seed.

## Consequences

- An index built on arm64 and one built on amd64 from the same texts can differ
  in the last bits of the vectors. The model ID (LP-5) stays the same; this is
  documented, not treated as a model change.
- Parallel reductions (for example a split dot product over cores) are not
  allowed in kernels. They are rarely needed: the matrices of an encoder offer
  enough independent output blocks.
