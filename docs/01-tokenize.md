# 01 – Tokenizer (`tokenize`)

The tokenizer splits text into token IDs, exactly as the model learned them during training. Any deviation
silently worsens the embeddings. That is why agreement with the reference is the top goal.

## Format

**TOK-001 MUST [V]** Loading from the Hugging Face format `tokenizer.json`. Unsupported components
cause a clear error naming the component when loading, never silently wrong behavior.

**TOK-002 SHOULD [V]** Additionally `vocab.txt` (BERT) and `sentencepiece.bpe.model` (XLM-R), if no
`tokenizer.json` is present.
*Implemented in v0.6.1 (ADR-015):* `tokenize.LoadDir` takes `tokenizer.json`, otherwise
`sentencepiece.bpe.model`, otherwise `vocab.txt` with `tokenizer_config.json`; result as in `transformers` 4.46.3.

## Pipeline

**TOK-010 MUST [V]** The pipeline follows the structure of `tokenizers`: normalizer → pre-tokenizer →
model → post-processing. Every stage is a separate component that can be tested on its own.

**TOK-011 MUST [V]** Normalizers: Unicode NFC, NFKC and NFD, lower case, strip accents
(`StripAccents`), BERT normalizer (control characters, Chinese characters), `Replace`, `Prepend`, `Sequence`.
Unicode normalization without a third-party package; tables are generated from the Unicode data and checked in.

**TOK-012 MUST [V]** Pre-tokenizers: `BertPreTokenizer`, `Whitespace`, `WhitespaceSplit`, `Punctuation`,
`Metaspace` (▁, for SentencePiece), `Sequence`.

**TOK-013 MUST [V]** Models: `WordPiece` (BERT) and `Unigram` (SentencePiece, XLM-R) with
Viterbi segmentation. Unknown characters produce the unknown token defined by the model.

**TOK-014 SHOULD [V]** Model `BPE` (for later models, e.g. GTE- or Qwen-based encoders).
*Implemented in v0.6.1 (ADR-015):* BPE with ByteLevel (GPT-2, RoBERTa), prefix/suffix, `fuse_unk`,
`byte_fallback`; dropout is rejected (not deterministic). Checked against GPT-2. Qwen patterns with a
`Split` regex are not supported yet.

**TOK-015 MUST [V]** Post-processing: `TemplateProcessing`, `BertProcessing`, `RobertaProcessing`
(special tokens such as `[CLS]`/`[SEP]` or `<s>`/`</s>`), token type IDs for sentence pairs.

## Output

**TOK-020 MUST [V]** Result per text: token IDs, attention mask, token type IDs, and the character offsets
of every token in the original text (byte and rune offsets).

**TOK-021 MUST [V]** Truncation to a maximum length (default from the model configuration), reporting
whether truncation happened. Special tokens are kept.

**TOK-022 MUST [V]** Sentence pairs (text A, text B) for cross-encoders and NLI (RNK), with the truncation
strategy `longest_first`.

**TOK-023 MUST [V]** Batch processing with padding to the longest sequence in the batch.

**TOK-024 MUST [V]** Counting tokens without full encoding (`Count(text) int`), fast enough for budget calculations.

**TOK-025 MUST [V]** Decoding IDs back to text (for debugging and tests).

## Correctness

**TOK-030 MUST [V]** Reference tests against `tokenizers` (Python) for every supported model: IDs and
offsets must match exactly.

**TOK-031 MUST [V]** The test corpus contains at least: everyday German, umlauts and ß, capitalization,
long compounds ("Donaudampfschifffahrtsgesellschaft"), abbreviations ("z. B."), numbers, amounts of money,
phone numbers, times, emojis, mixed languages, typos, whitespace sequences, empty strings, very long
texts, invalid UTF-8.

**TOK-032 MUST [V]** Invalid UTF-8 does not cause a crash or panic; it is handled as in the reference
(replacement character) or reported as an error; the behavior is documented.

**TOK-033 MUST [V]** Fuzz tests for loading and encoding.

## Performance

**TOK-040 SHOULD [V]** Encoding one sentence (≤ 64 tokens) in under 20 µs on one core of an Apple M1,
with no memory allocation in a reused encoder (target, measured and fixed in the milestone).

**TOK-041 MUST [V]** After loading, the tokenizer is immutable and usable from several goroutines at once.
