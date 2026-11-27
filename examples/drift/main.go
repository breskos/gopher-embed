// Command drift reports where the topic of a text stream changes (API-031).
//
// The first -warmup lines form a reference centroid. Every later line is
// compared with that centroid, and the similarity is fed to ADWIN from
// gopher-learn. After a detected change the reference is built again from
// the next lines. The reference is frozen on purpose: a centroid that keeps
// moving would follow the new topic and hide the change.
//
//	go run ./drift -model ../models/multilingual-e5-small < stream.txt
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/vec"
	"github.com/breskos/gopher-learn/drift"
)

func main() {
	model := flag.String("model", "models/multilingual-e5-small", "model package directory")
	delta := flag.Float64("delta", 0.1, "ADWIN confidence parameter; larger detects sooner")
	warmup := flag.Int("warmup", 10, "lines that form the reference centroid")
	verbose := flag.Bool("v", false, "print the similarity of every compared line")
	flag.Parse()

	var lines []string
	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		if s := strings.TrimSpace(sc.Text()); s != "" {
			lines = append(lines, s)
		}
	}
	if err := sc.Err(); err != nil {
		log.Fatal(err)
	}
	if *warmup < 2 {
		log.Fatal("warmup must be at least 2")
	}
	m, err := embed.Load(*model)
	if err != nil {
		log.Fatal(err)
	}
	vecs, err := m.Embed(context.Background(), lines, embed.Passage)
	if err != nil {
		log.Fatal(err)
	}

	det := drift.NewADWIN(*delta)
	var reference []float32
	seen := 0 // lines that formed the current reference
	for i, v := range vecs {
		if seen < *warmup {
			if seen == 0 {
				reference = append([]float32(nil), v...)
			} else {
				reference = vec.WeightedMean(nil, [][]float32{reference, v}, []float32{float32(seen), 1})
			}
			seen++
			continue
		}
		sim := vec.Cosine(v, reference)
		if *verbose {
			fmt.Printf("%4d %.4f %s\n", i+1, sim, lines[i])
		}
		if det.Add(float64(sim)) {
			fmt.Printf("drift before line %d: %s\n", i+1, lines[i])
			det.Reset()
			seen, reference = 0, nil
		}
	}
}
