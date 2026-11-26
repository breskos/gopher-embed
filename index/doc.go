// Package index stores vectors with IDs and typed metadata in namespaces and
// finds the most similar entries to a query (IDX-001 ff.).
//
// It does not depend on an encoder; any []float32 vectors of a fixed
// dimension can be stored, tagged with the ID of the model that produced
// them (LP-5).
//
// Status: not implemented yet (milestone v0.5).
package index
