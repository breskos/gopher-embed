package vec_test

import (
	"fmt"

	"github.com/breskos/gopher-embed/vec"
)

func ExampleCosine() {
	coffee := []float32{0.9, 0.1, 0.0}
	tea := []float32{0.8, 0.3, 0.1}
	weather := []float32{0.0, 0.2, 0.9}
	fmt.Printf("coffee/tea:     %.2f\n", vec.Cosine(coffee, tea))
	fmt.Printf("coffee/weather: %.2f\n", vec.Cosine(coffee, weather))
	// Output:
	// coffee/tea:     0.96
	// coffee/weather: 0.02
}

func ExampleMedoid() {
	group := [][]float32{
		{1.0, 0.0},
		{0.9, 0.1},
		{0.7, 0.3},
	}
	fmt.Println("most representative:", vec.Medoid(group))
	// Output:
	// most representative: 1
}

// Embeddings are float32; gopher-learn works with float64. Passing a buffer
// avoids an allocation per vector.
func ExampleToFloat64() {
	embedding := []float32{0.25, -0.5, 1}
	buf := make([]float64, 0, 384)
	features := vec.ToFloat64(buf, embedding)
	fmt.Println(features)
	// Output:
	// [0.25 -0.5 1]
}

func ExampleQuantizeInt8() {
	v := []float32{0.5, -1, 0.25}
	q := vec.QuantizeInt8(vec.Int8{}, v)
	fmt.Println(q.Values)
	fmt.Printf("%.3f\n", q.Dequantize(nil))
	// Output:
	// [64 -127 32]
	// [0.504 -1.000 0.252]
}
