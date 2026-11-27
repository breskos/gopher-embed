package tokenize_test

import (
	"fmt"

	"github.com/breskos/gopher-embed/tokenize"
)

func ExampleTokenizer_Encode() {
	// A small Unigram tokenizer from the test data; real models work the same.
	tok, err := tokenize.Load("../testdata/tinymodel/unigram/tokenizer.json")
	if err != nil {
		panic(err)
	}
	text := "Lea trinkt Kaffee im Café Krone."
	enc := tok.Encode(text)
	for i, t := range enc.Tokens {
		o := enc.Offsets[i]
		fmt.Printf("%-8s %4d  %q\n", t, enc.IDs[i], string([]rune(text)[o.Start:o.End]))
	}
	fmt.Println(tok.Decode(enc.IDs, true))
	// Output:
	// <s>         0  ""
	// ▁Lea       50  "Lea"
	// ▁           4  " "
	// trinkt    120  "trinkt"
	// ▁           4  " "
	// Kaffee     89  "Kaffee"
	// ▁im       128  " im"
	// ▁Café     122  " Café"
	// ▁Krone    125  " Krone"
	// .          26  "."
	// </s>        2  ""
	// <s> Lea trinkt Kaffee im Café Krone.</s>
}

func ExampleTokenizer_Count() {
	tok, err := tokenize.Load("../testdata/tinymodel/wordpiece/tokenizer.json")
	if err != nil {
		panic(err)
	}
	fmt.Println(tok.Count("Lea trinkt Kaffee im Café Krone."))
	// Output:
	// 7
}

func ExampleTokenizer_EncodePair() {
	tok, err := tokenize.Load("../testdata/tinymodel/wordpiece/tokenizer.json")
	if err != nil {
		panic(err)
	}
	enc, err := tok.EncodePair("Wo trinkt Lea Kaffee?", "Im Café Krone.")
	if err != nil {
		panic(err)
	}
	fmt.Println(enc.Tokens)
	fmt.Println(enc.TypeIDs)
	// Output:
	// [[CLS] Wo trinkt Lea Kaffee ? [SEP] I ##m Café Krone . [SEP]]
	// [0 0 0 0 0 0 0 1 1 1 1 1 1]
}
