# Examples: gopher-embed with gopher-learn

These programs combine embeddings from gopher-embed with the classic models of
gopher-learn (SUM-013, API-031). They live in their own module, so the library
itself keeps no dependencies (API-030).

They need a model package, for example multilingual-e5-small
(see [`docs/guide-model.md`](../docs/guide-model.md)):

```bash
gopher-embed fetch                                   # default model
cd examples
```

## Group lines of text

```bash
go run ./cluster -model ../models/multilingual-e5-small -k 3 < lines.txt
```

Prints the groups from k-means and the silhouette score.

## Find a change of topic

```bash
go run ./drift -model ../models/multilingual-e5-small -delta 0.1 < stream.txt
```

Each line is compared with a reference centroid of the first lines; ADWIN
watches the similarities. The reference is frozen on purpose: a centroid that
keeps moving would follow the new topic. Detection is slow for small changes
(a 0.08 drop in similarity needed about 90 lines in a test); a larger `-delta`
reacts sooner and gives more false alarms.

## Classify lines

```bash
go run ./classify -model ../models/multilingual-e5-small -train labelled.tsv "Der Zug kommt zu spät."
```

`labelled.tsv` has one `label<TAB>text` per line. The classifier is a small
network trained with `engine.Run`; with a few lines per class it is only a demo.
