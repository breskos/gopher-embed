// Command classify trains a classifier on embeddings of labelled lines and
// classifies new lines. Training input has one "label<TAB>text" per line,
// read from the file given with -train (API-031).
//
//	go run ./classify -model ../models/multilingual-e5-small -train labelled.tsv "Wo trinkt Lea Kaffee?"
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
	"github.com/breskos/gopher-learn/engine"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func main() {
	model := flag.String("model", "models/multilingual-e5-small", "model package directory")
	train := flag.String("train", "", "file with label<TAB>text lines")
	flag.Parse()
	if *train == "" || flag.NArg() == 0 {
		log.Fatal("usage: classify -train file.tsv [-model dir] text...")
	}

	f, err := os.Open(*train)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	var labels, texts []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		label, text, ok := strings.Cut(sc.Text(), "\t")
		if !ok {
			continue
		}
		labels, texts = append(labels, label), append(texts, text)
	}
	if err := sc.Err(); err != nil {
		log.Fatal(err)
	}

	m, err := embed.Load(*model)
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	vecs, err := m.Embed(ctx, texts, embed.Passage)
	if err != nil {
		log.Fatal(err)
	}

	set := learn.NewSet(nn.Classification)
	for _, l := range labels {
		if _, ok := set.ClassIndex(l); !ok {
			if err := set.AddClass(l); err != nil {
				log.Fatal(err)
			}
		}
	}
	for i, v := range vecs {
		if err := set.Add(learn.NewClassificationSample(vec.ToFloat64(nil, v), labels[i])); err != nil {
			log.Fatal(err)
		}
	}
	cfg := engine.DefaultConfig()
	cfg.Tries, cfg.Epochs, cfg.Seed = 3, 300, 1
	eng, err := engine.New(set, []int{16}, cfg)
	if err != nil {
		log.Fatal(err)
	}
	if err := eng.Run(ctx, engine.Accuracy); err != nil {
		log.Fatal(err)
	}
	net, _ := eng.Winner()

	queries, err := m.Embed(ctx, flag.Args(), embed.Query)
	if err != nil {
		log.Fatal(err)
	}
	for i, q := range queries {
		label, err := net.Classify(vec.ToFloat64(nil, q))
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s\t%s\n", label, flag.Arg(i))
	}
}
