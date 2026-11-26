# Performance

Measured values, updated with every milestone (LP-8, NFA-014). Targets that
the requirements leave open are fixed here once measured.

Machine: Apple M1 (4 performance + 4 efficiency cores), macOS, Go 1.27.4.
Command: `go test -run '^$' -bench . ./internal/kernels/ ./vec/`

## Kernels (v0.1)

Matrix multiplication `c = a · bᵀ`, shapes of one layer of a 384-dimensional
MiniLM-L12 model. Details and consequences in
[ADR-008](adr/008-kernel-spike.md).

| Shape (tokens × out × in) | naive | tiled, 1 core | tiled, all cores |
|---|---|---|---|
| 16 × 384 × 384 | 1.7 GFLOP/s | 23.8 GFLOP/s | 52 GFLOP/s |
| 16 × 1536 × 384 | 1.7 | 23.8 | 75 |
| 16 × 384 × 1536 | 1.6 | 24.7 | 56 |
| 64 × 384 × 384 | 1.7 | 23.8 | 64 |
| 64 × 1536 × 384 | 1.7 | 23.5 | 84 |
| 64 × 384 × 1536 | 1.6 | 24.3 | 72 |

| Operation | Time |
|---|---|
| dot product, 384 float32 | 108 ns |
| dot product, 384 int8 | 125 ns |

## Not measured yet

Tokenizer (TOK-040), encoder latency and throughput (NFA-010 – NFA-012),
index search and loading (IDX-050), name matching (MAT-032).
