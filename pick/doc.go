// Package pick chooses the best candidates for an LLM prompt: combined
// scoring by relevance, recency and importance, diverse selection (MMR),
// near-duplicate removal, selection under token budgets and a semantic
// cache (SEL-001 ff.).
//
// The requirements call this package "select", which is a Go keyword; see
// docs/adr/001-package-name-pick.md. Requirement IDs keep the SEL prefix.
//
// The package works on candidate lists from any source and does not depend
// on the index package (SEL-040).
//
// Status: not implemented yet (milestone v0.6).
package pick
