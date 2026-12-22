package rerank_test

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-embed/rerank"
)

// Setup downloads the pinned model once (about 0.5 GB for Small); later calls
// work offline.
func ExampleSetup() {
	ctx := context.Background()
	r, err := rerank.Setup(ctx, "models", rerank.Small)
	if err != nil {
		log.Fatal(err)
	}
	passages := []string{
		"Schurwolle stammt von Schafen.",
		"Der ICE braucht von Berlin nach München etwa vier Stunden.",
	}
	scores, err := r.Score(ctx, "Wie lange dauert die Bahnfahrt nach München?", passages)
	if err != nil {
		log.Fatal(err)
	}
	for i, s := range scores {
		fmt.Println(s, passages[i])
	}
}
