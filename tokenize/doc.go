// Package tokenize turns text into token IDs exactly like the Hugging Face
// tokenizers library does for the supported models (TOK-001 ff.).
//
// The pipeline follows tokenizers: normalizer, pre-tokenizer, model
// (WordPiece, Unigram) and post-processor. A loaded tokenizer is immutable
// and safe for concurrent use (TOK-041).
//
// Status: not implemented yet (milestone v0.2).
package tokenize
