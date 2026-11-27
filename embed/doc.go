// Package embed is the high-level entry point: it loads a model package
// (weights, tokenizer, sentence-transformers configuration and manifest)
// and turns texts into embeddings for a role (API-001 ff.).
//
//	m, err := embed.Load("models/multilingual-e5-small")
//	vecs, err := m.Embed(ctx, []string{"Lea trinkt Kaffee im Café Krone."}, embed.Passage)
//	q, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
//
// Texts are prepared exactly like sentence-transformers does (role prefix,
// Python-style stripping, truncation to the model's max_seq_length), so the
// embeddings match it within the tolerances of ENC-050.
//
// Model packages are created with the command `gopher-embed fetch`; the
// library itself never accesses the network (LP-7).
package embed
