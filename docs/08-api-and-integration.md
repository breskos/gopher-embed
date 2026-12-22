# 08 – API, CLI, model management, integration

## Overall API (`embed`)

**API-001 MUST [V]** One entry point that loads a model package and combines tokenizer, encoder and prefixes:

```go
m, err := embed.Load("models/multilingual-e5-small-int8")
vecs, err := m.Embed(ctx, []string{"Lea trinkt Kaffee im Café Krone."}, embed.Passage)
q, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
```

**API-002 MUST [V]** An interface for consumers, so that they can be swapped without depending on internals
(in urbs42 Ollama or other providers also stand behind it):

```go
type Embedder interface {
    Embed(ctx context.Context, texts []string, role Role) ([][]float32, error)
    Dim() int
    ModelID() string   // e.g. "intfloat/multilingual-e5-small@<revision>/int8"
    MaxTokens() int
}
```

**API-003 MUST [V]** Errors are typed and checkable with `errors.Is` (e.g. `ErrUnsupportedArchitecture`,
`ErrModelMismatch`, `ErrCorruptFile`, `ErrDimensionMismatch`).

**API-004 MUST [V]** No global state; several models can be loaded at the same time.
*Exception since v0.10 (ADR-022):* the speed figures in `stats.Default`. They never influence results.

**API-005 MUST [V]** Optional logging via `log/slog`, silent by default.

## Model package

**API-010 MUST [V]** A model package is a directory with: weights (safetensors or ENC-012), `config.json`,
`tokenizer.json`, pooling configuration and a `manifest.json`.

**API-011 MUST [V]** The manifest contains: model identifier with revision, architecture, dimension, maximum
tokens, pooling, normalization, prefixes per role, quantization, the model's license, source, checksums of all files.

**API-012 MUST [V]** Checksums are verified when loading.

**API-013 MUST [V]** The model identifier in the manifest is the basis of LP-5 (index and vectors carry it).

## Command-line tool `gopher-embed`

**API-020 MUST [V]** `fetch <hf-model> [--revision]`: downloads a model from Hugging Face and creates a model
package with a manifest. The download itself is in package `fetch`, which applications can
call as well (ADR-021). Nothing else accesses the network, except `rerank.Setup` through `fetch` (LP-7).

**API-021 MUST [V]** `quantize <package> <target>`: creates an int8 model package and reports the quality
values from ENC-042.

**API-022 MUST [V]** `embed <package> [--role] < text`: prints embeddings as JSON lines.

**API-023 MUST [V]** `search <index> <package> "<query>" [--ns] [--k]`: search for trying things out.

**API-024 MUST [V]** `bench <package>`: measures latency, throughput and memory on the current machine.

**API-025 SHOULD [V]** `verify <package>`: checks a package against checked-in reference values, if present.

**API-026 SHOULD [V]** `inspect <index>`: namespaces, count, model identifier, size.

## Interplay with gopher-learn

**API-030 MUST [V]** gopher-embed does not depend on gopher-learn (LP-1). The interplay runs through
`[]float32`/`[]float64` (ENC-071).

**API-031 MUST [V]** Examples for: training a classifier on embeddings, k-means on embeddings,
drift detection on similarity values.

## Integration into urbs42 (consumer, for orientation)

**API-040 MUST [V]** urbs42 uses the library for: memory retrieval, importance estimation (with gopher-learn),
summarization, rumor tracking, knowledge from conversations (`match`), preference matching, voice guard,
fact guard, prompt selection under a budget, semantic cache, inspector search and character consistency tests.
Details in urbs42 `docs/adr/004-text-und-embedding-bibliothek.md` (German, in the urbs42 repository).

**API-041 MUST [V]** The most important load assumptions follow from this: hundreds of namespaces (one per
character), each with a few thousand to tens of thousands of entries; many small searches instead of a few large
ones; frequent embedding of single short sentences; regular atomic saving together with the world state.
