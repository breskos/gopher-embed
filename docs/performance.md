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

## Tokenizer (v0.2)

`go test -run '^$' -bench Encode ./tokenize/`, one core. "short" is
"Lea trinkt Kaffee im Café Krone." (≈ 11 tokens), "long" is a 70-word
paragraph repeated to ≈ 530 characters.

| Tokenizer | short | long | allocations (short) |
|---|---|---|---|
| multilingual-e5-small | 13.8 µs | 194 µs | 139 |
| paraphrase-multilingual-MiniLM-L12-v2 | 13.7 µs | 202 µs | 167 |
| tiny Unigram | 8.3 µs | – | 151 |
| tiny WordPiece | 12.7 µs | 199 µs | 137 |

TOK-040 (< 20 µs per sentence) is met. The second part of TOK-040 (no
allocations with a reused encoder) is not done yet.

## Not measured yet

Encoder latency and throughput (NFA-010 – NFA-012),
index search and loading (IDX-050), name matching (MAT-032).
