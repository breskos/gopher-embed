# 03 – Vector index (`index`)

The index stores vectors with an identifier and metadata, and finds the most similar ones to a query.

## Data model

**IDX-001 MUST [V]** An entry has: identifier (string, unique within the namespace), vector, metadata.

**IDX-002 MUST [V]** Metadata is typed: strings, integers, floating-point numbers, timestamps, booleans
and string lists (tags). No arbitrary JSON.

**IDX-003 MUST [V]** Namespaces: an index is split into separate areas. A search only sees the given
namespaces. In urbs42 every character has its own namespace, so that knowledge technically cannot leak
between characters.

**IDX-004 MUST [V]** Search across several namespaces in one call (e.g. character + shared world facts);
the result contains the namespace of each hit.

**IDX-005 MUST [V]** Every index carries the model identifier and the dimension (LP-5). Inserting or searching
with a different dimension or model identifier is an error.

## Operations

**IDX-010 MUST [V]** Insert, replace (same identifier), delete, get by identifier, count, iteration.

**IDX-011 MUST [V]** Search: top-k by cosine (or dot product for normalized vectors), optionally with a
minimum similarity. Result: identifier, namespace, similarity, metadata.

**IDX-012 MUST [V]** Metadata filters in the search: equality, inequality, ranges (`<`, `<=`, `>`, `>=`),
`in`, tag contained, combination with `and`/`or`/`not`. Filtering happens during the search, not afterwards,
so that k hits are returned whenever there are k.

**IDX-013 MUST [V]** Batch search: several queries in one call, executed in parallel.

**IDX-014 MUST [V]** Delete, copy and rename whole namespaces (e.g. when a character leaves the city).

**IDX-015 MUST [V]** Concurrent reads from many goroutines; writes are safe against readers.

## Search methods

**IDX-020 MUST [V]** Exact search (brute force) as the basic method. It is the reference for all approximate
methods and is active automatically for small namespaces (default: fewer than 5,000 entries).

**IDX-021 SHOULD [V]** HNSW as an approximate method for large namespaces, with configurable parameters
(M, efConstruction, efSearch) and a seed for reproducible building.

**IDX-022 SHOULD [V]** Quality limit for HNSW: recall@10 ≥ 0.95 against exact search with 100,000 vectors
of 384 dimensions at the default settings.

**IDX-023 MUST [V]** The method is transparent per namespace: callers notice only the speed, not the API.

## Storage

**IDX-030 MUST [V]** Vectors are stored either as float32 or as int8 (scale per vector). With int8, the best
candidates can optionally be re-scored with float32 if the float32 vectors are present.

**IDX-031 MUST [V]** Deleted entries are marked and removed by compaction; compaction runs on request or
automatically above a share of deleted entries.

## Persistence

**IDX-040 MUST [V]** Save and load to one file per index (or a directory with one file per namespace,
selectable). Versioned format with a checksum.

**IDX-041 MUST [V]** Atomic saving: write to a temporary file, then rename. A crash during saving leaves the
previous valid state.

**IDX-042 MUST [V]** Deterministic output: same content, same file (stable order).
*Deviation since v0.9 (ADR-010):* namespaces with an HNSW graph are written in memory order together with the
graph; their file also depends on the insertion order. Namespaces without a graph stay byte-identical.

**IDX-043 MUST [V]** Rebuild: a function rebuilds an index from a sequence of (identifier, text, metadata)
and an encoder (LP-5). Progress and cancellation via `context.Context`.

**IDX-044 MUST [V]** Loading checks format, version, checksum and model identifier; damaged files return an
error, never a panic. Fuzz tests for the loader.

## Performance

**IDX-050 SHOULD [V]** Targets on an Apple M1 (measured and fixed in the milestone): exact search over
10,000 vectors × 384 dimensions under 1 ms; HNSW search over 100,000 vectors under 1 ms; loading 100,000
vectors under 200 ms.
