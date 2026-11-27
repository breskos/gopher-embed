# ADR-013: Weight-only int8 quantization

Status: accepted (2026-11-27)

## Context

ENC-040 [V] proposes int8 linear layers with per-output-channel weight
scales, dynamically quantized activations and int32 accumulation. OFE-03 is
decided: pure Go, no assembly (ADR-008). Without SIMD dot-product
instructions, Go has to widen every int8 to int32 before multiplying.

Measured on an Apple M1, one core, matrix shapes of e5-small:

| Kernel | Throughput |
|---|---|
| float32 × float32 (4×4 tile) | 24 GFLOP/s |
| int8 × int8 → int32 (4×4 tile) | 5.3 GOP/s |
| float32 × int8 weights (4×4 tile, convert on load) | 20 GFLOP/s |

## Decision

- Quantization is **weight-only**: linear weights are stored as int8 with
  one scale per output channel, the word embedding table as int8 with one
  scale per token (ENC-041). Activations stay float32; the kernel
  (`kernels.MatMulF32I8TransB`) converts weights on the fly and multiplies
  by the scale at the end. ENC-040 is adapted accordingly (it is [V]).
- Position and token type embeddings, biases and LayerNorm stay float32.
- Quantized models are stored in `model.gemb`: the container of ADR-007,
  a JSON header with the configuration and a tensor directory, and 8-byte
  aligned tensor data. `encoder.Load` prefers `model.gemb` over
  `model.safetensors`; the configuration must match `config.json`.
- `gopher-embed quantize` writes the int8 package and reports the quality
  against the float32 original on embedded German sentences
  (`internal/qualityset`); it fails if ENC-042 is not met.

## Consequences

- Memory of e5-small: 471 MB → 137 MB (NFA-012: < 200 MB). Load time
  1.3 s → 0.4 s. Speed: about 5–10 % slower than float32.
- Quality (ENC-042, 84–93 German sentences): e5-small mean cosine 0.99987,
  minimum 0.99906, recall@10 loss 1.3 pp; paraphrase-MiniLM 0.99988 /
  0.99917 / 0.75 pp. Weight-only quantization is more accurate than
  quantizing activations as well.
- If assembly is ever allowed, a true int8 kernel could be added behind the
  same `linear` type without changing the file format.
