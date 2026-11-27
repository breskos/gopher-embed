# ADR-011: Tokenizer compatibility decisions

Status: accepted (2026-11-26)

## Context

The goal of package `tokenize` is identical output to Hugging Face
tokenizers 0.20.3 for the same `tokenizer.json` (TOK-030). Several of its
behaviors are surprising; this records which ones are reproduced and how.

## Decisions

1. **Offsets in runes.** The normalized text keeps, per rune, the range of
   original runes it came from (a port of `NormalizedString` that works on
   runes instead of bytes). The Python reference reports code point offsets,
   so the results are the same. Byte offsets are derived from rune offsets.
2. **Invalid UTF-8.** Replaced like Python's
   `bytes.decode("utf-8", errors="replace")` (Unicode "maximal subpart"
   practice): a truncated but valid prefix becomes one U+FFFD, every other
   invalid byte one each. `strings.ToValidUTF8` would merge runs and is not
   used.
3. **Precompiled normalizer.** Reproduces SentencePiece and tokenizers
   exactly, including the quirks: graphemes shorter than 6 bytes are looked
   up as a whole, and the trie lookup uses the *shortest* matching prefix.
4. **Unigram ties.** Viterbi candidates are visited in the order of
   tokenizers' `encode_optimized`; a later candidate wins only with a
   strictly higher score. Consecutive unknown characters are fused. Unknown
   characters score `min_score - 10`.
5. **Added tokens** are split off the raw text before normalization; the
   longest match wins. With `lstrip`/`rstrip` the surrounding white space
   belongs to the token, including its text. `single_word` and normalized
   non-special added tokens are rejected as unsupported until a model needs
   them.
6. **Truncation and padding from `tokenizer.json` apply by default**, as in
   tokenizers (the paraphrase model truncates to 128). `WithTruncation` and
   `WithPadding` return modified copies; the encoder sets the model's
   maximum length explicitly.
7. **Decode with `skipSpecial`** skips only added tokens marked special, as
   in tokenizers; a template token that is not in the added vocabulary is
   kept.
8. **Count** (TOK-024) counts model tokens without special tokens and
   without truncation.
9. **Character classes from tokenizers itself.** Control characters,
   white space, punctuation, combining marks and lowercase mappings come
   from tables derived from tokenizers code point by code point
   (`tokenize/compat_tables.go`), not from Go's `unicode` package, whose
   Unicode version changes with the Go release (ADR-004).
10. **Unsupported settings fail.** Regex patterns that Go's `regexp` cannot
   compile, truncation stride or left direction, fixed padding, byte
   fallback, RobertaProcessing with `trim_offsets` and unknown components all
   return `ErrUnsupported` with the name, never a silent approximation
   (TOK-001).

## Consequences

Every decision is covered by reference data generated with the Python
library: the corpus for the candidate models and the tiny tokenizers, pairs,
truncation strategies and padding, and synthetic tokenizers that combine the
components the candidate models do not use
(`testdata/reference/tokenize/components`).
