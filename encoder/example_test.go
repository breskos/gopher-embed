package encoder_test

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/tokenize"
)

// Classify runs the classification head of a checkpoint; most applications
// use the packages nli and rerank instead.
func ExampleModel_Classify() {
	const dir = "../testdata/tinymodel/deberta" // random weights, three labels
	m, err := encoder.Load(dir)
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenize.LoadDir(dir)
	if err != nil {
		log.Fatal(err)
	}
	e, err := tok.EncodePair("Lea trinkt Kaffee.", "Lea trinkt etwas.")
	if err != nil {
		log.Fatal(err)
	}
	logits, err := m.Classify(context.Background(), []encoder.Input{{IDs: e.IDs}})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(len(encoder.Softmax(logits[0])), m.Labels())
	// Output: 3 [entailment neutral contradiction]
}
