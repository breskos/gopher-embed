# Guide: retrieval for LLM prompts

This guide shows how the packages fit together to fill a prompt with the
right memories of a character (NFA-041). It uses the defaults of urbs42:
model `multilingual-e5-small`, one index namespace per character plus a
shared `world` namespace, an index directory with one file per namespace.

## 1. Model and index

```bash
gopher-embed fetch                       # default model, once
gopher-embed quantize models/multilingual-e5-small models/e5-int8
```

```go
m, err := embed.Load("models/e5-int8")
ix, err := index.LoadDir("data/index", index.LoadOptions{ModelID: m.ModelID()})
// or, the first time:
ix, err := index.New(index.Options{ModelID: m.ModelID(), Dim: m.Dim()})
```

Store a memory with the metadata the selection needs:

```go
v, err := m.EmbedOne(ctx, "Jonas hat seinen Job in der Bäckerei verloren.", embed.Passage)
err = ix.Upsert("lea", index.Entry{ID: "m-4711", Vector: v, Meta: index.Metadata{
    "wann":    index.Time(simTime),
    "wichtig": index.Int(9),
    "art":     index.String("erinnerung"),
}})
err = ix.SaveDir("data/index") // writes only changed namespaces
```

## 2. Search

```go
q, err := m.EmbedOne(ctx, "Was ist mit Jonas' Arbeit?", embed.Query)
hits, err := ix.Search(index.Query{
    Vector:     q,
    Namespaces: []string{"lea", "world"}, // Lea never sees Jonas' memories
    K:          50,                      // more than fits; pick decides
    Filter:     index.Ne("art", index.String("geheim")),
    ModelID:    m.ModelID(),
})
```

Up to 5,000 entries per namespace the search is exact. Larger namespaces use an HNSW graph, which is
approximate: check the recall on your own data, or set `index.Options.ApproximateFrom` to a negative
value to keep the search exact ([ADR-010](adr/010-hnsw.md)). A short hit list can be scored again more
precisely with a cross-encoder, see [guide-rerank.md](guide-rerank.md).

## 3. Score, deduplicate, diversify, fit the budget

`pick` works on plain candidates; copy what it needs from the hits:

```go
cands := make([]pick.Candidate, len(hits))
for i, h := range hits {
    e, _ := ix.Get(h.Namespace, h.ID)
    cands[i] = pick.Candidate{
        ID: h.Namespace + "/" + h.ID, Text: texts[h.ID], Vector: e.Vector,
        Similarity: float64(h.Score),
        Meta: map[string]any{"wann": h.Meta["wann"].TimeValue(), "wichtig": h.Meta["wichtig"].IntValue()},
    }
}

scored, err := pick.Scorer{
    Weights:         pick.Weights{Relevance: 1, Recency: 0.5, Importance: 1},
    TimeField:       "wann",
    ImportanceField: "wichtig",
    HalfLife:        3 * 24 * time.Hour, // simulation time
    Now:             simTime,
    Normalization:   pick.MinMax,
}.Score(cands)

unique, err := pick.RemoveDuplicates(scored, 0.97, pick.KeepMoreImportant)
diverse, err := pick.MMR(unique, 20, 0.7)

res, err := pick.Fill([]pick.Pot{
    {Name: "erinnerungen", Budget: 300, Candidates: diverse},
    {Name: "fakten", Budget: 150, Candidates: facts},
}, pick.BudgetOptions{Count: llmTokenCount, CarryOver: true, Order: pick.Chronological, OrderTimeField: "wann"})
```

`llmTokenCount` must count tokens of the target LLM, not of the encoder.
Every selected item carries `Relevance`, `Recency`, `Importance` and `Score`
for logging or an inspector (SEL-005).

## 4. Semantic cache

```go
cache, err := pick.NewCache[string](pick.CacheOptions{Threshold: 0.97, MaxEntries: 5000, MaxAge: 6 * time.Hour})
scope := pick.Scope(map[string]string{"figure": "lea", "task": "dialog"})
if hit, ok := cache.Get(scope, q, simTime); ok && hit.Similarity > 0.98 {
    return hit.Value // no LLM call
}
answer := callLLM(prompt)
cache.Put(scope, q, answer, simTime, float64(tokensOf(answer)))
log.Println(cache.Stats().HitRate(), cache.Stats().Saved)
```

## Thresholds depend on the model

`multilingual-e5-small` places most sentences between 0.7 and 0.9 cosine
similarity. Values such as the duplicate threshold, the cache threshold and
`RelevanceRange` for `pick.Fixed` must be calibrated on real data of the
application and changed together with the model (ADR-009).
