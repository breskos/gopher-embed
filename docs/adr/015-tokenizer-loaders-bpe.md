# ADR-015: Tokenizer loaders and BPE

Status: accepted (2026-11-27)

## Context

TOK-002 [V] asks for tokenizers built from `vocab.txt` (BERT) and
`sentencepiece.bpe.model` (XLM-R) when a model has no `tokenizer.json`.
TOK-014 [V] asks for the BPE model for later encoders. The rule of ADR-011
still holds: the result must equal the Python reference token by token.

The question is which Python behavior is "the reference" for the loaders.
transformers builds a fast tokenizer from these files with its converters
(`BertConverter`, `XLMRobertaConverter`). For XLM-R, today's converter
(transformers 4.46.3) differs from the one that produced the
`tokenizer.json` files shipped with e5 and MiniLM: it strips white space at
the end (`Strip`), replaces runs of spaces by `▁` instead of a space, and
marks `<mask>` as `lstrip`/`normalized`. On the 47 corpus cases this changes
5 tokenizations, all at trailing or repeated white space.

## Decision

- The loaders reproduce what transformers 4.46.3 builds from the file
  alone: `BertTokenizerFast(vocab_file)` and
  `XLMRobertaTokenizerFast(vocab_file)`. They build the same component
  graph as a `tokenizer.json` document and run it through the normal
  loader, so there is one tokenization code path.
- `tokenize.LoadDir` prefers `tokenizer.json`, then
  `sentencepiece.bpe.model`, then `vocab.txt` (+ `tokenizer_config.json`).
  A model that ships a `tokenizer.json` therefore keeps its exact behavior.
- The SentencePiece file is read with a minimal protobuf wire-format
  reader (standard library only). Only Unigram models are accepted.
- BPE is a port of `models::bpe`: merge priority queue ordered by rank and
  position, `continuing_subword_prefix`, `end_of_word_suffix`, unknown
  tokens with `fuse_unk`, `byte_fallback`, `ignore_merges`. Dropout is
  refused because it is random (LP-2).
- Byte-level BPE needs the `ByteLevel` pre-tokenizer, decoder and
  post-processor. The GPT-2 split pattern uses a look-ahead
  (`\s+(?!\S)`), which Go's `regexp` lacks, so it is matched by hand with
  Oniguruma's ordered alternation. `RobertaProcessing` with `trim_offsets`
  is now supported.
- Older files without a model `type` (GPT-2) are recognized by their
  fields, as tokenizers does.

## Consequences

- Reference data: `generate.py loaders` writes references for a tiny
  `vocab.txt` (cased via `tokenizer_config.json` and with the defaults), a
  tiny SentencePiece model, the real e5 SentencePiece model and GPT-2
  (MIT); `generate.py tokenize` adds four synthetic BPE tokenizers
  (GPT-2 style, RoBERTa style, prefix/suffix/unknown, byte fallback). All
  match exactly.
- `\p{L}` and `\p{N}` in the GPT-2 pattern come from Go's Unicode tables.
  They can differ from Oniguruma's for characters added in newer Unicode
  versions. The corpus and GPT-2 reference show no difference.
- With byte fallback, all byte tokens of one character report that
  character's offsets, as the Python reference does.
- `gopher-embed fetch` accepts models without `tokenizer.json`.
