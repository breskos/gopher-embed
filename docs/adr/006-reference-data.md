# ADR-006: Format of reference test data

Status: accepted (2026-11-26)

## Context

Tokenizer and encoder are tested against Python reference implementations
(TOK-030, ENC-050). Python runs once on a developer machine; CI only reads the
checked-in results (ENC-051).

## Decision

- Inputs live in `testdata/de/corpus.jsonl` (TOK-031) and
  `testdata/de/similarity.jsonl` (ENC-053). Go reads them through
  `internal/testcorpus`, Python through `scripts/reference/generate.py`.
  Invalid UTF-8 is stored as `hex`, long texts with `repeat`.
- Tokenizer references: `testdata/reference/tokenize/<model>.jsonl.gz`. The
  first line is `{"meta": {...}}` with model, revision and library versions,
  then one line per case: `ids`, `tokens`, `type_ids`, `attention_mask`,
  `offsets`. Offsets are in Unicode code points (the unit of the Python
  binding); Go tests convert them to byte and rune offsets.
- Embedding references: `testdata/reference/embed/<model>/meta.json`
  (ids, dimension, versions, modules) and `vectors.f32.gz`, row-major
  little-endian float32.
- The tiny model (ENC-052) lives in `testdata/tinymodel/wordpiece` with its
  references in `reference/`; a tiny Unigram tokenizer in
  `testdata/tinymodel/unigram`. Weights are float16 and the reference is
  computed from exactly these rounded weights in float32.
- The tiny tokenizers are built from word, suffix and substring counts with
  alphabetical tie-breaking, not trained: the trainers in `tokenizers` break
  ties in hash-map order and give different vocabularies on every run.
- Gzip files are written with `mtime=0` and torch runs single-threaded, so
  regenerating with the same versions gives byte-identical files (checked
  2026-11-26 by running the script twice).
- Invalid UTF-8 is decoded by Python with one U+FFFD per invalid byte for the
  corpus cases; the Go tokenizer must use the same rule, not
  `strings.ToValidUTF8`, which merges runs into one replacement character
  (TOK-032).
- Model revisions and library versions are pinned in the script and in
  `scripts/reference/requirements.txt`.

## Consequences

Reference files are small enough for the repository (tokenizer references and
vectors for about 50 texts). Model weights are never checked in; real-model
tests download them in CI and cache them (NFA-031).
