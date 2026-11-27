// Package tokenize turns text into token IDs exactly like the Hugging Face
// tokenizers library does for the same tokenizer.json (TOK-001 ff.).
//
// The pipeline follows tokenizers: added tokens are split off the raw text,
// the rest is normalized, pre-tokenized, tokenized by the model and finally
// wrapped by the post-processor. Every token carries rune and byte offsets
// into the original text.
//
// Supported components:
//
//   - normalizers: NFC, NFD, NFKC, NFKD, Lowercase, StripAccents,
//     BertNormalizer, Replace, Prepend, Strip, Precompiled (SentencePiece),
//     Sequence
//   - pre-tokenizers: BertPreTokenizer, WhitespaceSplit, Metaspace,
//     ByteLevel, Sequence
//   - models: Unigram (SentencePiece, XLM-R), WordPiece (BERT), BPE
//     (byte-level like GPT-2 and RoBERTa, prefix/suffix, byte fallback;
//     no dropout)
//   - post-processors: TemplateProcessing, BertProcessing, RobertaProcessing,
//     ByteLevel
//   - decoders: Metaspace, WordPiece, ByteLevel
//
// Without tokenizer.json, LoadDir builds the tokenizer from
// sentencepiece.bpe.model (XLM-R) or vocab.txt (BERT) exactly as
// transformers does (TOK-002, docs/adr/015-tokenizer-loaders-bpe.md).
//
// Anything else is rejected when loading with an error that wraps
// ErrUnsupported and names the component; it is never silently ignored.
//
// Correctness is tested against the Python library on a German corpus
// (testdata/de): IDs, tokens, offsets, pairs, truncation, padding and
// decoding must match exactly (TOK-030).
//
// Invalid UTF-8 is replaced by U+FFFD like Python's
// bytes.decode("utf-8", errors="replace"); each replaced sequence counts as
// one rune in the offsets (TOK-032).
//
// A Tokenizer is immutable after loading and safe for concurrent use
// (TOK-041). WithTruncation and WithPadding return modified copies.
// Truncation and padding settings in tokenizer.json are applied by default,
// as in tokenizers.
//
// Unicode tables (normalization, grapheme clusters) are generated from
// Unicode 16.0 and do not depend on the Go release (docs/adr/004-unicode.md).
package tokenize
