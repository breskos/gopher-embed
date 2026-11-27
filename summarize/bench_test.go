package summarize

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"
)

func benchVectors(n, dim int) [][]float32 {
	r := rand.New(rand.NewPCG(7, 8))
	vs := make([][]float32, n)
	for i := range vs {
		vs[i] = make([]float32, dim)
		for j := range vs[i] {
			vs[i][j] = float32(r.NormFloat64())
		}
	}
	return vs
}

func BenchmarkSplit(b *testing.B) {
	s, _ := NewSplitter(SplitOptions{})
	text := strings.Repeat("Lea trinkt Kaffee im Café Krone, z. B. am 3. April um 19.30 Uhr. Dr. Müller sagt: „Komm her!“ Dann ging er… ", 50)
	b.SetBytes(int64(len(text)))
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		s.Split(text)
	}
}

func BenchmarkGroupAverage(b *testing.B) {
	vs := benchVectors(200, 384)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := Group(vs, GroupOptions{Linkage: Average, Threshold: 0.2}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSummarize(b *testing.B) {
	vs := benchVectors(200, 384)
	items := make([]Item, len(vs))
	for i := range items {
		items[i] = Item{Text: fmt.Sprint("satz ", i), Vector: vs[i]}
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := Summarize(items, SummaryOptions{MaxItems: 5, Diverse: true}); err != nil {
			b.Fatal(err)
		}
	}
}
