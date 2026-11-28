# 02 – Encoder (`encoder`, `vec`)

The encoder computes the forward pass of a transformer encoder and produces sentence embeddings.

## Architectures

**ENC-001 MUST [V]** BERT architecture (`BertModel`): word, position and token-type embeddings,
LayerNorm, multi-head self-attention, feed-forward, residual connections.

**ENC-002 MUST [V]** XLM-RoBERTa architecture (`XLMRobertaModel`), including the position IDs starting at
`padding_idx + 1` and without token-type dependence, as in the reference.

**ENC-003 MUST [V]** All relevant values come from `config.json`: number of layers, hidden size,
heads, intermediate size, activation (`gelu` exact with erf, `gelu_new`/tanh approximation, `relu`),
`layer_norm_eps`, maximum positions, vocabulary size. Unsupported values cause a clear error when loading.

**ENC-004 SHOULD [V]** Extensible to further architectures (e.g. NomicBERT, GTE with RoPE) without
changing the existing ones.

## Weights

**ENC-010 MUST [V]** Loading from `safetensors` (float32, float16, bfloat16; converted to float32 when
loading). Own parser, without a third-party package.

**ENC-011 MUST [V]** Checks when loading: all expected tensors present, shapes match the configuration,
no NaN or infinity values. Missing or surplus tensors are reported by name.

**ENC-012 MUST [V]** Own compact binary format for already quantized models (version in the header,
checksum), so that int8 models load quickly and stay small.

**ENC-013 SHOULD [V]** Memory-saving loading through memory mapping, where the operating system allows it,
with a fallback to normal reading.
*Implemented in v0.6.1 (ADR-016):* `model.gemb` is mapped on macOS, Linux and BSD, otherwise read;
`encoder.WithoutMemoryMap()` forces reading. The index is still read (v0.9).

## Computation

**ENC-020 MUST [V]** The attention mask is applied correctly; padded positions do not affect the result.
One text gives the same embedding alone and in a batch.

**ENC-021 MUST [V]** Pooling: mean over valid tokens, CLS token, and configuration from
`modules.json`/`1_Pooling/config.json` of sentence-transformers.

**ENC-022 MUST [V]** L2 normalization optional, default as set in the model package.

**ENC-023 MUST [V]** Batch processing with sorting by length, so that little padding is needed.
The order of the results matches the input.

**ENC-024 MUST [V]** Parallelization over all cores (batches and large matrix multiplications), with a
bit-identical result for every number of cores (LP-4).

**ENC-025 MUST [V]** Optimized kernels in pure Go: dot products with several accumulators and FMA,
cache-friendly blocking (comparable to gopher-learn).

**ENC-026 MUST [V]** Cancellation via `context.Context` between layers and batches.

**ENC-027 MUST [V]** Long texts: truncation (default) or splitting into overlapping sections with
configurable length and overlap; section embeddings are returned individually or averaged, depending on the call.

## Roles and prefixes

**ENC-030 MUST [V]** Roles `Query` and `Passage`. The model package determines which prefix is put in front
for each role (e.g. `query: ` and `passage: ` for E5). Callers do not need to know the prefixes.

**ENC-031 SHOULD [V]** Further roles extensible through the manifest (e.g. instruction prefixes for
instruction-based models).

## Quantization

**ENC-040 MUST [V]** int8 quantization of the linear layers with scales per output channel; activations
quantized dynamically per row, accumulation in int32.
*Changed in v0.4 (ADR-013):* only the weights are stored as int8, the arithmetic is done in float32. In pure Go
(OFE-03), int8×int8 is 4.5× slower than float32; weight quantization achieves the memory saving at almost the
same speed and with better accuracy.

**ENC-041 MUST [V]** The embedding table can also be stored as int8 (for multilingual models it is the
largest part of the model).

**ENC-042 MUST [V]** Quality limit: on the reference corpus, the cosine similarity between int8 and float32
embeddings is on average ≥ 0.99 and in the worst case ≥ 0.97. The ranking of a test search (Recall@10) may
differ by at most 2 percentage points.

**ENC-043 MUST [V]** Quantization is an offline step in the command-line tool (API); the result is a model
in the format of ENC-012.

## Correctness

**ENC-050 MUST [V]** Reference tests against sentence-transformers: for every supported model, in float32
mode, the cosine similarity to the reference vector is ≥ 0.9999, and the maximum absolute deviation per
component is below 1e-4.

**ENC-051 MUST [V]** Reference values are generated with a script (`scripts/reference/`, Python) and checked
in as compressed test data. The script names the versions used.

**ENC-052 MUST [V]** A small test model (randomly initialized, few layers, a few KB) is in the repository,
so that unit tests run without a download. Tests with real models run in the CI with cached model files.

**ENC-053 MUST [V]** German quality test: a small collection of German sentence pairs with the expected
ranking (similar/dissimilar) as a plausibility check for every model.

## Supported models

**ENC-060 MUST [V]** At least one of the following models is fully supported and tested:
`intfloat/multilingual-e5-small` (XLM-R, 384 dimensions) or
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (XLM-R, 384 dimensions).
The default model is `multilingual-e5-small` (OFE-01 decided [E], ADR-009).

**ENC-061 SHOULD [V]** `BAAI/bge-m3` (XLM-R large, 1024 dimensions) as a larger, more accurate option.

**ENC-062 SHOULD [V]** An English BERT model (e.g. `all-MiniLM-L6-v2`) as a small reference case for BERT.

## Package `vec`

**ENC-070 MUST [V]** Helper functions for `[]float32`: dot product, cosine, L2 norm, normalizing,
mean, weighted mean, centroid, medoid, distance.

**ENC-071 MUST [V]** Conversion `[]float32` ↔ `[]float64` for gopher-learn, without additional allocation
when a target buffer is passed.

**ENC-072 SHOULD [V]** int8 quantization of single vectors (scale per vector) for the index (IDX-030).
