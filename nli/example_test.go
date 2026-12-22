package nli_test

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-embed/nli"
)

// The model directory is created with "gopher-embed fetch", see
// docs/guide-model.md.
func ExampleModel_Classify() {
	m, err := nli.Load("models/mdeberta-nli")
	if err != nil {
		log.Fatal(err)
	}
	res, err := m.Classify(context.Background(), "Lea trinkt Kaffee im Café Krone.", "Lea ist im Café.")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Label, res.Probs[res.Label])
}
