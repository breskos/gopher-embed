# ADR-014: Vector index design and file format

Status: accepted (2026-11-27)

## Context

v0.5 builds the index of `docs/03-index.md`: namespaces, typed metadata,
filters during the search, float32 or int8 vectors, atomic deterministic
persistence, and a rebuild from source texts. HNSW follows in v0.9; until
then every search is exact (IDX-020). OFE-05 (one file per index or one
file per namespace as the default) is open.

## Decisions

- **Storage per namespace:** IDs, vectors (contiguous `n × dim`), `1/‖v‖`,
  metadata and a deleted flag in insertion order, plus an ID → position map.
  Upserting an existing ID marks the old entry deleted. Compaction rewrites
  a namespace without deleted entries, manually or when their share exceeds
  `CompactRatio` (default 0.25, only for namespaces with ≥ 64 entries).
- **Similarity** is cosine: `dot(q, v) · 1/‖q‖ · 1/‖v‖`. Vectors are stored
  as given; `Get` returns them unchanged. With int8 storage the unit vector
  is quantized with one scale per vector (ENC-072) and scored with an int8
  dot product; with `KeepFloat` the best `4·K` candidates are rescored with
  float32 vectors.
- **Ordering:** score, then namespace, then ID. Every partial top-k list and
  the merge use this total order, so results do not depend on how a large
  search is split across cores, and equal scores never reorder.
- **Filters** are an expression tree (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`,
  `In`, `HasTag`, `Exists`, `And`, `Or`, `Not`) evaluated per entry during
  the scan. Comparisons with missing fields or incomparable kinds are
  false; `Ne` is `Not(Eq)`. Int and Float compare numerically.
- **Metadata** has six kinds: string, int64, float64, time (Unix
  nanoseconds, no location), bool, tags (sorted, deduplicated strings).
- **File format:** container of ADR-007 with kind `INDX`, version 1. Payload:
  a JSON header (model ID, dimension, storage, namespace names), then per
  namespace the entry count and the entries sorted by ID: ID, float32
  vector and/or int8 vector with scale, metadata sorted by name. Deleted
  entries are never written. Equal contents give equal files (IDX-042).
  `fileformat.DecodeFile` checks the header length against the real file
  size before allocating; every length in the payload is bounds-checked
  (fuzz test).
- **Directory mode:** one file per namespace, named by the hex-encoded
  namespace name (valid on every file system). `SaveDir` writes only
  namespaces changed since the last save and removes files of deleted or
  renamed namespaces afterwards. Each file is written atomically; the
  directory as a whole is not (a crash can leave some namespaces new and
  others old, never a broken file).
- **OFE-05:** both modes are implemented and selectable (IDX-040). The
  library has no default; callers choose `Save` or `SaveDir`. The proposal
  for urbs42 is the directory mode, because it writes only changed
  characters.
- **Rebuild** takes an `iter.Seq[Document]` and an `Encoder` interface
  (`EmbedDocuments`, `ModelID`, `Dim`), implemented by `embed.Model`, so the
  index does not depend on model packages (LP-6).

## Consequences

Measured on an M1 (8 cores): exact search in 10 000 × 384 vectors 0.38 ms
(float32 and int8); loading 100 000 × 384 vectors 196 ms (float32) and
126 ms (int8). Writers block readers for the duration of an upsert; for
urbs42's many small namespaces this is short. HNSW (v0.9) will plug in per
namespace behind the same API (IDX-023).
