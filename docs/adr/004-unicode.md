# ADR-004: Unicode tables and version

Status: accepted (2026-11-26)

## Context

The tokenizer must reproduce Hugging Face tokenizers exactly (TOK-030).
tokenizers uses Rust crates with their own Unicode data:
`unicode-normalization-alignments` for NFC/NFD/NFKC/NFKD,
`unicode-segmentation` for grapheme clusters (used by the `Precompiled`
normalizer of SentencePiece models), and the Rust standard library for white
space. TOK-011 forbids third-party packages; Go's `unicode` package follows
the Unicode version of the Go release, which changes over time.

## Decision

- `internal/unicodedata/gen` generates `internal/unicodedata/tables.go` from
  the Unicode Character Database, version **16.0.0**: grapheme break
  properties, Extended_Pictographic, Indic_Conjunct_Break, canonical
  combining classes, decomposition mappings and composition exclusions.
  The UCD files are downloaded by hand (commands in the generator); only the
  generated file is checked in.
- `internal/unicodedata` implements UAX #29 extended grapheme clusters and
  UAX #15 normalization on these tables. Both are tested with the official
  conformance files (`GraphemeBreakTest.txt`, `NormalizationTest.txt.gz`):
  all 1 093 grapheme cases and all normalization lines pass.
- Normalization also reports per output rune how it maps to the input
  (inserted, replaced, merged), in the convention of tokenizers'
  `NormalizedString::transform`, so offsets stay exact.
- Character classes that tokenizers takes from Rust crates (BertNormalizer's
  control and white space test, BertPreTokenizer's punctuation, Rust's
  `char::is_whitespace`, StripAccents' marks, Lowercase) are not taken from
  Go's `unicode` package either: `scripts/reference/generate.py compat` asks
  tokenizers about every code point and writes `tokenize/compat_tables.go`.
  This was needed: with Go 1.24, `unicode` treats U+D7FF as unassigned and
  BertNormalizer removed it, unlike tokenizers and unlike Go 1.27 (found by
  the CI matrix).

## Consequences

- Results do not change when Go updates its Unicode version.
- Moving to a newer Unicode version is a deliberate step: regenerate, run
  the conformance and reference tests, and note it in the CHANGELOG.
- If the reference library moves to tables that disagree for some
  characters, the reference tests show it; the corpus contains combining
  sequences, emoji sequences and regional indicators for that reason.
