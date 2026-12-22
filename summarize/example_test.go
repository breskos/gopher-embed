package summarize_test

import (
	"fmt"
	"log"

	"github.com/breskos/gopher-embed/summarize"
)

func ExampleSplitter() {
	s, err := summarize.NewSplitter(summarize.SplitOptions{})
	if err != nil {
		log.Fatal(err)
	}
	for _, x := range s.Split("Dr. Weber kommt am 3. April. Er bringt z. B. Kuchen mit.") {
		fmt.Println(x.Text)
	}
	// Output:
	// Dr. Weber kommt am 3. April.
	// Er bringt z. B. Kuchen mit.
}
