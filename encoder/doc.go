// Package encoder runs the forward pass of transformer encoders in pure Go
// and pools the token states into sentence embeddings (ENC-001 ff.).
//
// Supported: BertModel and XLMRobertaModel with absolute position
// embeddings; GELU (exact and tanh) and ReLU; weights in safetensors as
// F32, F16, BF16 or F64; mean, CLS, max and mean-sqrt-len pooling and L2
// normalization as configured by sentence-transformers. Anything else is
// rejected when loading with ErrUnsupportedArchitecture.
//
// The tokens of all inputs of a call are packed into one matrix, without
// padding; attention is computed per input. A text therefore gets the same
// embedding alone and in any batch, bit for bit, and the result does not
// depend on the number of goroutines (ENC-020, ENC-024, ADR-012).
//
// Results match sentence-transformers within 1e-6 per component for the
// tested models (ENC-050: tolerance 1e-4).
//
// Working memory is reused across calls, so a model that embeds again and
// again allocates only its results (NFA-013). model.gemb is memory-mapped
// where the operating system allows it (ENC-013,
// docs/adr/016-memory-reuse-and-mapping.md).
//
// The package works on token IDs; package embed adds the tokenizer, role
// prefixes and long-text handling.
package encoder
