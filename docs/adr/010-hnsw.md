# ADR-010: HNSW parameters, graph persistence and mapping

Status: accepted (2026-11-27)

## Context

v0.9 adds the approximate search for large namespaces (IDX-021 ff.): HNSW,
with a quality bound (IDX-022) and a transparent switch (IDX-023). It also
persists the graph (9.4) and maps the index file into memory (9.5).

## Decisions

- **Parameters:** M = 16 links per node above layer 0 and 2·M on layer 0,
  EfConstruction = 200, EfSearch = 64, seed 1 by default. The switch to HNSW
  is at 5,000 live entries per namespace (`ApproximateFrom`; negative
  disables it). Parameters and the threshold are stored in the file header,
  so a loaded index behaves like the one saved.
- **Layers and random draws** come from a PCG generator with the seed; the
  generator state is saved with the graph, so inserts after a load continue
  the same sequence (ADR-002).
- **Neighbour selection** uses the heuristic of the paper (a candidate is kept
  only if it is closer to the query than to the neighbours already kept),
  filled up with the best rejected candidates.
- **Filters and deletions** are applied inside the graph search: deleted and
  filtered entries are walked through but not returned. A very selective
  filter lowers the recall, because the search explores more nodes than it
  returns.
- **Deviation from IDX-042, accepted:** a namespace with a graph is saved
  with all positions in memory order and the graph in the file. Its file
  therefore depends on the insertion history as well as on the content.
  Namespaces without a graph (below the threshold) are still written in ID
  order, byte-identical for the same content. The alternative, rebuilding the
  graph in ID order on every save, takes minutes at 100,000 entries and would
  not allow regular saves (API-041).
- **Mapping (ENC-013):** `LoadOptions.Map` keeps the float and int8 vector
  blocks in the mapped file. Format version 2 aligns these blocks to 4 bytes
  relative to the payload start; the payload begins at byte 24 of the file,
  so the alignment holds in the mapping. Views are used only if the host is
  little-endian and the address is aligned; otherwise the data is copied.
  Every write copies first, because views are capacity-limited. The mapping is
  released when the index is garbage collected.
- **Derived data:** the unit vectors of the graph are not stored; they are
  computed from the stored vectors on load (memory is paid for them on the
  heap, not in the file).

## Measurements (Apple M1)

| | result | target |
|---|---|---|
| recall@10, 100,000 × 384, clustered data, ef 64 | 1.000 | ≥ 0.95 (IDX-022) |
| build, 100,000 × 384 | 3.1 min | — |
| search, 100,000 × 384, ef 64 | 3.7 ms | < 1 ms (IDX-050) **not met** |
| recall@10, 100,000 × 384, uniformly random vectors, ef 64 | 0.089 | — |

The random case is a limit of the approach: uniformly random vectors in 384
dimensions have no neighbourhood structure, and nearest neighbours are almost
as far apart as the rest. Embeddings group by topic and are far closer to the
clustered case. The test measures with clustered vectors and fresh queries
(`TestHNSWTargetSize`, run with `HNSW_LARGE=1`).

## Consequences

The search latency target of IDX-050 is open. Likely levers are a smaller
EfSearch with a measured recall, int8 distance kernels in the graph, and
lower memory traffic from the unit-vector copy. These are the next step, not
part of this ADR.
