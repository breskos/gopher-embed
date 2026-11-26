# Changelog

All notable changes are listed here. Versions follow semantic versioning;
before v1.0.0 minor versions may break the API (NFA-042).

## Unreleased (v0.2)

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
