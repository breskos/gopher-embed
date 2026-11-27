// Command cluster groups lines of text by their embeddings with k-means
// from gopher-learn (SUM-013, API-031).
//
//	go run ./cluster -model ../models/multilingual-e5-small -k 3 < lines.txt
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
	"github.com/breskos/gopher-learn/cluster"
)

func main() {
	model := flag.String("model", "models/multilingual-e5-small", "model package directory")
	k := flag.Int("k", 3, "number of clusters")
	flag.Parse()

	lines := readLines(os.Stdin)
	if len(lines) < *k {
		log.Fatalf("need at least %d lines, got %d", *k, len(lines))
	}
	m, err := embed.Load(*model)
	if err != nil {
		log.Fatal(err)
	}
	vecs, err := m.Embed(context.Background(), lines, embed.Passage)
	if err != nil {
		log.Fatal(err)
	}
	points := make([][]float64, len(vecs))
	for i, v := range vecs {
		points[i] = vec.ToFloat64(nil, v)
	}
	_, labels, err := cluster.Fit(points, cluster.Config{K: *k})
	if err != nil {
		log.Fatal(err)
	}
	score, err := cluster.Silhouette(points, labels)
	if err != nil {
		log.Fatal(err)
	}
	for c := 0; c < *k; c++ {
		fmt.Printf("group %d:\n", c)
		for i, l := range labels {
			if l == c {
				fmt.Printf("  %s\n", lines[i])
			}
		}
	}
	fmt.Printf("silhouette %.3f\n", score)
}

func readLines(f *os.File) []string {
	var out []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if s := strings.TrimSpace(sc.Text()); s != "" {
			out = append(out, s)
		}
	}
	if err := sc.Err(); err != nil {
		log.Fatal(err)
	}
	return out
}
