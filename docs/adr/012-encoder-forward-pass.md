# ADR-012: Encoder forward pass without padding

Status: accepted (2026-11-26)

## Context

ENC-020 requires that a text gets the same embedding alone and in a batch,
ENC-023 asks for batching with little padding, and ENC-024 for bit-identical
results with any number of cores. The usual approach pads all inputs of a
batch to the longest one and masks the padding in attention.

## Decision

- The tokens of all inputs are **packed** into one `[N, hidden]` matrix
  without padding. Linear layers, LayerNorm and activations work row by
  row on it, so they cannot mix inputs. Attention is computed per input and
  head over that input's rows only. There is no attention mask and no
  wasted work on padding.
- Matrix products use `internal/kernels.MatMulTransB`, whose every output
  element is one accumulator summed in a fixed order, whatever tile computes
  it (ADR-002). Rows of a text therefore get the same bits regardless of
  which other texts are packed with them, and regardless of the number of
  workers.
- `embed` still sorts inputs by length and cuts batches by a token budget
  (default 8192 tokens), only to bound memory.
- Numerics: LayerNorm statistics, softmax sums and mean pooling accumulate
  in float64; GELU uses float64 `math.Erf`. Query, key and value weights
  are fused into one `[3·hidden, hidden]` matrix at load time.
- Texts are prepared exactly like sentence-transformers: role prefix, then
  Python `str.strip()` (`tokenize.TrimSpacePython`), then truncation to
  `max_seq_length`. Without the stripping, e5 embeddings of texts with
  leading or trailing white space differed by up to 0.018.

## Consequences

- Measured agreement with sentence-transformers on the German corpus:
  e5-small max |Δ| 2.5e-7, paraphrase-MiniLM 6.3e-7, tiny BERT 4.8e-7,
  tiny XLM-R 1.5e-7 (tolerance 1e-4).
- Attention for one input runs on one goroutine per head; very long single
  texts parallelize only over heads. Acceptable for the short texts of
  urbs42 (API-041).
