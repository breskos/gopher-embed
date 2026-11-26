# ADR-003: Candidate models – architecture and tokenizer

Status: accepted (2026-11-26)

## Context

ENC-060 names `intfloat/multilingual-e5-small` and
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` as candidates
for the default model and calls them "XLM-R". The order of the roadmap
(WordPiece and Unigram in v0.2, BERT and XLM-R in v0.3) depends on what they
really are.

## Findings (from the Hugging Face files, 2026-11-26)

| | multilingual-e5-small | paraphrase-multilingual-MiniLM-L12-v2 | bge-m3 |
|---|---|---|---|
| revision | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | – |
| architecture | `BertModel` (`model_type: bert`) | `BertModel` (`model_type: bert`) | `XLMRobertaModel` |
| layers / hidden / heads / FFN | 12 / 384 / 12 / 1536 | 12 / 384 / 12 / 1536 | 24 / 1024 / 16 / 4096 |
| vocabulary | 250 037 | 250 037 | 250 002 |
| activation, LayerNorm eps | gelu, 1e-12 | gelu, 1e-12 | gelu, 1e-5 |
| max positions, type vocab, pad id | 512, 2, 0 | 512, 2, 0 | 8194, 1, 1 |
| tokenizer | XLM-R SentencePiece (Unigram) | XLM-R SentencePiece (Unigram), `do_lower_case: true` in tokenizer_config | XLM-R SentencePiece |
| pooling | mean | mean | (CLS, to check) |
| Normalize module | yes | no | – |
| license | MIT | Apache-2.0 | – |

## Decision

- Both default candidates are **BERT architecture with a Unigram tokenizer**.
  v0.2 implements Unigram first, then WordPiece. v0.3 implements BERT first;
  it is enough for both candidates. XLM-R (ENC-002) follows for bge-m3.
- The pooling and normalization come from `modules.json` per model
  (ENC-021, ENC-022): e5-small normalizes, paraphrase-MiniLM does not.

## Tokenizer details (from `tokenizer.json`, verified 2026-11-26)

| | multilingual-e5-small | paraphrase-multilingual-MiniLM-L12-v2 |
|---|---|---|
| normalizer | `Sequence[Precompiled, Replace(Regex " {2,}" → " ")]` | `Precompiled` |
| pre-tokenizer | `Metaspace(▁, add_prefix_space: true)` | `Sequence[WhitespaceSplit, Metaspace(▁, add_prefix_space: true)]` |
| model | `Unigram`, 250 002 pieces, `unk_id` 3, no byte fallback | same |
| post-processor | `TemplateProcessing` `<s> $A </s>`, pair `<s> $A </s> </s> $B </s>`, all type IDs 0 | same |
| decoder | `Metaspace` | `Metaspace` |
| truncation / padding in file | none | 128, `LongestFirst` / `BatchLongest`, pad id 1 |
| added tokens | `<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3, `<mask>`=250001 | same |
| sentence-transformers | `max_seq_length` 512, `do_lower_case` false | `max_seq_length` 128, `do_lower_case` false |

Consequences for v0.2:

- `Precompiled` (SentencePiece charsmap) is required; TOK-011 is extended
  accordingly.
- `Replace` needs regex patterns; the pattern used here works with Go's
  `regexp`.
- `Metaspace` appears in the legacy form `add_prefix_space`; the loader must
  accept it as well as the newer `prepend_scheme`.
- The tokenizer vocabulary (250 002) is smaller than the embedding table
  (250 037); the extra rows are never used.
- `do_lower_case: true` in the paraphrase model's `tokenizer_config.json`
  has no effect: neither the fast tokenizer nor sentence-transformers
  lowercase.

## Quality check (ENC-053, preliminary)

On the 16 German triples in `testdata/de/similarity.jsonl` both models rank
every similar sentence above the dissimilar one (16/16; e5 with `query: ` /
`passage: ` prefixes). e5 places all cosines in a narrow band (mean margin
0.055), paraphrase-MiniLM spreads them (0.404); margins are not comparable
across models. The set is too small to decide OFE-01; that happens in v0.4
with a larger set.
