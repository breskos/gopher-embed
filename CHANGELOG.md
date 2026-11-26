# Changelog

All notable changes are listed here. Versions follow semantic versioning;
before v1.0.0 minor versions may break the API (NFA-042).

## Unreleased (v0.1)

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
