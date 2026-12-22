// Package index stores vectors with IDs and typed metadata in namespaces and
// finds the most similar entries to a query (IDX-001 ff.).
//
// Namespaces are separate: a search sees only the namespaces it names, so
// knowledge cannot leak between them (in urbs42, one namespace per
// character, plus shared ones such as world facts). One search can cover
// several namespaces; every hit reports its namespace.
//
// Search uses cosine similarity, top-k, an optional minimum score and
// metadata filters that are applied during the search. It is exact (brute
// force, IDX-020) up to Options.ApproximateFrom entries per namespace
// (default 5,000). Larger namespaces use an HNSW graph (IDX-021, ADR-010):
// the search is approximate, and a very selective filter lowers the recall.
// A negative ApproximateFrom keeps the search exact. Results are ordered by
// score, then namespace, then ID, so they are deterministic.
// Large searches are split across cores; batches of queries run in
// parallel.
//
// Vectors are kept as float32 or int8 (one scale per vector), optionally
// with float32 copies for rescoring (IDX-030). Deleted entries are marked
// and removed by compaction (IDX-031).
//
// Indexes are saved to a directory with one file per namespace (SaveDir,
// the default for urbs42, OFE-05) or to one file (Save), atomically, with
// checksum, deterministically (IDX-040 – IDX-042). Every index carries the model ID of its vectors;
// mixing models is an error (LP-5). Rebuild recreates an index from its
// source documents and an Encoder such as embed.Model (IDX-043).
//
// The package does not depend on any model package (LP-6).
package index
