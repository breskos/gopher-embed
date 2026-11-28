package index_test

import (
	"fmt"
	"time"

	"github.com/breskos/gopher-embed/index"
)

func Example() {
	ix, err := index.New(index.Options{ModelID: "example-model@1/float32", Dim: 3})
	if err != nil {
		panic(err)
	}
	day := func(d int) index.Value { return index.Time(time.Date(2026, 11, d, 12, 0, 0, 0, time.UTC)) }
	ix.Upsert("lea",
		index.Entry{ID: "kaffee", Vector: []float32{0.9, 0.1, 0}, Meta: index.Metadata{"wichtig": index.Int(3), "wann": day(20)}},
		index.Entry{ID: "jonas-job", Vector: []float32{0.1, 0.9, 0.2}, Meta: index.Metadata{"wichtig": index.Int(8), "wann": day(26)}},
		index.Entry{ID: "regen", Vector: []float32{0.2, 0.1, 0.9}, Meta: index.Metadata{"wichtig": index.Int(1), "wann": day(27)}},
	)
	ix.Upsert("world", index.Entry{ID: "cafe-krone", Vector: []float32{0.8, 0.2, 0.1}})

	hits, err := ix.Search(index.Query{
		Vector:     []float32{1, 0, 0},
		Namespaces: []string{"lea", "world"},
		K:          2,
	})
	if err != nil {
		panic(err)
	}
	for _, h := range hits {
		fmt.Printf("%s/%s %.3f\n", h.Namespace, h.ID, h.Score)
	}

	// Only important memories of the last week.
	hits, _ = ix.Search(index.Query{
		Vector:     []float32{1, 0, 0},
		Namespaces: []string{"lea"},
		K:          5,
		Filter:     index.And(index.Ge("wichtig", index.Int(2)), index.Ge("wann", day(21))),
	})
	fmt.Println(len(hits), hits[0].ID)
	// Output:
	// lea/kaffee 0.994
	// world/cafe-krone 0.963
	// 1 jonas-job
}
