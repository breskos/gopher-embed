# ADR-019: DeBERTa-v2 forward pass and classification head

Status: accepted (2026-11-28)

## Context

OFE-04 chose `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` as the NLI model for
v0.10 (RNK-010 – RNK-013). It uses the DeBERTa-v2 architecture
(`DebertaV2ForSequenceClassification`), which the encoder did not support (ENC-004 asks for
new architectures without changes to the API). DeBERTa-v2 differs from BERT in three places:

1. **Embeddings.** Word embeddings and LayerNorm only. The model has no absolute position
   embeddings (`position_biased_input: false`) and no token types (`type_vocab_size: 0`).
2. **Disentangled attention.** The score of query *i* and key *j* is
   `(qᵢ·kⱼ + qᵢ·Kᵣ + kⱼ·Qᵣ) / √(3·d)`. Here *r* is the bucket of the relative distance *i − j*,
   and `Kᵣ`, `Qᵣ` are the relative embeddings projected with the layer's key and query
   weights (`share_att_key`). The terms are content-to-content, content-to-position (c2p)
   and position-to-content (p2c). Distances up to half the bucket count map to themselves.
   Larger distances map logarithmically up to `max_relative_positions`
   (`make_log_bucket_position`). The relative embeddings are layer-normed once
   (`norm_rel_ebd: layer_norm`).
3. **Head.** A pooler (dense layer and GELU on the first token) followed by a linear
   classifier with one output per label.

## Decision

- **New architecture `encoder.DebertaV2`**, loaded from `config.json` with
  `model_type: deberta-v2`. Only the DeBERTa-v3 variant is supported: relative attention with
  log buckets, c2p and p2c, shared keys, layer-normed relative embeddings, no absolute
  positions, no convolution layer, `embedding_size = hidden_size`. Any other option fails with
  `ErrUnsupportedArchitecture` and names the option (ENC-003). This covers all DeBERTa-v3
  checkpoints we know of. Each further variant would need its own reference model.
- **Same forward pass.** Packing without padding, fused QKV, float64 statistics, and the layer
  structure (attention output and FFN with residual LayerNorm) are shared with BERT (ADR-012).
  Only the embeddings and the score computation branch on the architecture. A batch therefore
  gives the same bits as single inputs and as any worker count (ENC-020, ENC-024). A test
  checks this.
- **Precomputed position projections.** `Kᵣ` and `Qᵣ` depend only on the weights. They are
  computed once at load time for all 2 × 256 buckets and every layer (2 × 12 × 512 × 768
  floats = 38 MB for mDeBERTa-base). Computing them per call would add two
  `[512, 768] × [768, 768]` products per layer, more than the whole forward pass of a short
  pair. They are derived from the stored weights, including int8 ones, so a quantized model
  computes the same before and after `Save`/`Load`.
- **One relative index for c2p and p2c.** transformers gathers p2c at `−bucket(j − i)`. The
  bucket function is odd, so that is `bucket(i − j)`, the same row as c2p. The bucket table
  is computed in float32 like PyTorch. It matches transformers for all 512 distances of the
  real configuration (checked-in table, `TestRelativeBucketsReference`).
- **Classification API in package encoder.** `Model.Classify(ctx, []Input) ([][]float32,
  error)` returns logits. `Labels()` returns `id2label`, `HasClassifier()` says whether a
  head is present, and `Softmax` converts logits to probabilities (RNK-012). Pairs are
  tokenized with `tokenize.Tokenizer.EncodePair`. DeBERTa ignores the token type IDs, as
  transformers does. The head is loaded for DeBERTa only. For BERT and XLM-R checkpoints the
  pooler and classifier tensors are still ignored, which leaves cross-encoders (RNK-001) as a
  follow-up. The premise/hypothesis NLI API (`nli` package) builds on `Classify` and comes
  later.
- **Tokenizer.** The model's `tokenizer.json` (Strip + Precompiled normalizer, Metaspace,
  Unigram, `[CLS] A [SEP] B [SEP]`) already works with package tokenize. It produces the
  Python token IDs for all 2,000 PAWS-X pairs. Nothing had to be added.
- **gemb format.** `model.gemb` stores the relative embeddings, their LayerNorm and the head
  under new tensor names (`relative.*`, `head.*`). Format version 1 is unchanged, because
  files of BERT and XLM-R models are identical to before.

## Reference data

`scripts/reference/generate.py nli` writes:

- `testdata/tinymodel/deberta`: a random 2-layer DeBERTa-v2 classifier with 8 position
  buckets, so the log buckets already apply to short inputs. Hidden states of every layer
  and logits for 6 single texts and 4 pairs. It runs in CI without downloads (ENC-052).
- `testdata/reference/nli/mdeberta-v3-base-xnli`: all 2,000 German PAWS-X test pairs with the
  Python token IDs and logits (one pair at a time, unpadded, float32), hidden states of the
  shortest pair after the embeddings, the first and the last layer, and the bucket table.
  The reference test needs the model in the Hugging Face cache (CI fetches it). By default
  it runs 48 pairs; `GOPHER_EMBED_NLI_PAIRS=all` runs all 2,000 and compares accuracy and F1
  with Python.

## Consequences

- Measured agreement with transformers 4.46.3: tiny DeBERTa logits max |Δ| 4.2e-6; mDeBERTa
  logits max |Δ| 5.1e-5 over all 2,000 German PAWS-X pairs (tolerance 1e-4), identical predictions, accuracy 0.7355 and F1 0.7465 as in Python; hidden states max |Δ| 4e-5 after layer 12.
- Speed: about 200 ms per pair (average 65 tokens, batches of 16, all cores of a Mac; float32).
- Memory: the precomputed projections add 38 MB to the 1.1 GB of float32 weights (557 MB as
  float16 on disk). int8 brings the weights to about 400 MB, most of it the 251,000 × 768
  word embedding table.
- The attention score needs three dot products per pair of tokens instead of one. For short
  pairs the linear layers dominate, so the forward pass costs about as much as a BERT-base
  forward pass of the same length.
