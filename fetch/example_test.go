package fetch_test

import (
	"context"
	"log"
	"os"

	"github.com/breskos/gopher-embed/fetch"
)

// Ensure downloads only when the directory does not hold the pinned commit.
func ExampleEnsure() {
	err := fetch.Ensure(context.Background(), fetch.Client{},
		"cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825",
		"models/mmarco-mminilmv2-l12-h384-v1", os.Stderr)
	if err != nil {
		log.Fatal(err)
	}
}
