package embed_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/vec"
)

func Example() {
	// A tiny test package; real packages are created with
	// `gopher-embed fetch intfloat/multilingual-e5-small`.
	m, err := embed.Load("../testdata/tinymodel/xlmr")
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	docs, err := m.Embed(ctx, []string{
		"Lea trinkt Kaffee im Café Krone.",
		"Der Bus nach Hamburg fährt um acht.",
	}, embed.Passage)
	if err != nil {
		panic(err)
	}
	q, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
	if err != nil {
		panic(err)
	}
	fmt.Println(m.ModelID(), m.Dim())
	// The package normalizes, so the dot product is the cosine similarity.
	// The tiny model has random weights; with a real model the first
	// document is clearly closer.
	fmt.Printf("%.3f %.3f\n", vec.Dot(q, docs[0]), vec.Dot(q, docs[1]))
	// Output:
	// gopher-embed/tiny-xlmr@testdata/float32 32
	// 0.998 0.990
}
