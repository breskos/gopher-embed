# ADR-016: Reused working memory and memory-mapped models

Status: accepted (2026-11-27)

## Context

NFA-013 [V]: reused encoders and searches must not allocate in steady
state, or only a constant amount. ENC-013 [V]: load models through memory
mapping where the operating system allows it, falling back to reading.

Before this change, a batch of 32 short texts allocated 9.2 MB per
`Embed` call (the hidden states, QKV, FFN buffers and attention scores),
and loading the int8 e5 model copied 114 MB from the read buffer into new
slices.

## Decision

- `encoder.Model` keeps a small free list of workspaces (hidden states,
  QKV, FFN, attention scores, pooling sums), at most one per worker. A
  call takes one, grows it if needed and returns it. A free list is used
  instead of `sync.Pool`, which empties itself on every garbage
  collection. Workspaces of very large batches (more than 64 MB in the
  FFN buffer) are not kept, so a single outlier does not pin memory.
- Attention distributes (input, head) pairs with an atomic counter
  instead of a channel, and scores live in the workspace.
- What remains per call is the result (one block for all vectors) and a
  constant amount for goroutines and closures, independent of the number
  of tokens. A test checks this.
- Index search allocates per call only the top-k lists per worker chunk
  and the hits, independent of the index size. A test checks 8,192 against
  163,840 entries.
- The tokenizer reserves its output slices and looks pieces up without
  converting runes to strings: 76 instead of 139 allocations for a short
  sentence. Its allocations remain proportional to the output (tokens and
  pre-tokenized words), which `Encoding` returns to the caller anyway.
- `fileformat.MapFile` maps a file read-only (`syscall.Mmap`, `MAP_SHARED`)
  on macOS, Linux and the BSDs, and reads it elsewhere. `model.gemb`
  tensors become views into the file contents (`unsafe.Slice`; float32
  only on little-endian hosts with aligned data, otherwise copied). This
  also removes the copy when the file is read instead of mapped.
- The mapping is released by `runtime.AddCleanup` on a handle that every
  copy of the weights references (`Quantize` copies share it), so it lives
  exactly as long as a model uses it. `encoder.WithoutMemoryMap()` reads
  the file instead.
- The index is not mapped: it is mutable (upsert, compaction), and
  writing into a read-only mapping would crash. Mapping a graph index is
  part of v0.9 (HNSW).

## Consequences

- e5 int8: loading takes 29 ms instead of 70–93 ms; the Go heap holds 1 MB
  instead of 114 MB, and several processes share the weights through the
  page cache.
- A file replaced with `WriteFileAtomic` (rename) does not affect a
  mapped model: it keeps the old inode.
- `unsafe` is used in two small functions in `encoder/quantize.go`. It is
  part of the standard library and does not need cgo (LP-1).
