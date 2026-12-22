# Guide: reranking search results

Package `rerank` re-scores a short list of candidates for a query, for example the first
20 results of an index search (RNK-002). A cross-encoder reads the query and each passage
together, so its scores are more precise than the embedding similarity, but each pair costs
one model call. Use it on a short list, not on the whole index. Design details are in
[ADR-021](adr/021-xlmr-head-and-fetch-package.md).

## 1. Choose a size

Two models are offered. Both are tested with exactly the revisions below (RNK-001).

| Size | Model | Revision (commit) | Parameters | License |
| --- | --- | --- | --- | --- |
| `rerank.Large` (`large`) | `BAAI/bge-reranker-v2-m3` | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | 568 M | Apache-2.0 |
| `rerank.Small` (`small`) | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `1427fd652930e4ba29e8149678df786c240d8825` | 118 M | Apache-2.0 |

Measured on German test sets (CPU, fp32, nDCG@10):

| Size | GermanDPR (nDCG@10) | PAWS-X (nDCG@10, 200 queries with 10 passages) | Time per pair* |
| --- | --- | --- | --- |
| Large | 0.864 | 0.950 | 0.21 s |
| Small | 0.830 | 0.922 | 0.05 s |

\* One run on a shared CPU (Python, PyTorch), for orientation only. Measure on your own hardware.

Go (`rerank` package, `TestQualityEval`, M1, 8 cores), on the first 20 GermanDPR queries with the
top-20 candidates of e5-small (the full 300-query run did not finish within the test time limit):

| Size | nDCG@10 (20 queries) | Time per pair (GermanDPR passages) |
| --- | --- | --- |
| Small | 0.730 | 0.56 s |
| Large | not finished: more than 30 minutes for 20 queries | more than 4.5 s |

The Python result for the same first 300 queries is in the table above; the Go figure uses only 20
queries and is not comparable with it. Long passages are the main cost: the probe in
[guide-stats.md](guide-stats.md) uses short sentences and needs about 14 ms per pair with Small.
Open: the Go forward pass is slower than PyTorch on long inputs (see `docs/guide-stats.md`).

Use Large when quality matters most and the list is short. Use Small on machines where
Large is too slow or too large in memory.

## 2. Fetch and load

`rerank.Setup` makes sure the model is in `root/<model name>` at the pinned commit and loads
it. It downloads only when the files are missing or the commit differs, so it can run at every
start-up:

```go
ctx := context.Background()
size, err := rerank.ParseSize(*model) // "large" or "small", from a command-line switch
if err != nil {
	log.Fatal(err)
}
r, err := rerank.Setup(ctx, "models", size) // downloads into models/<model name> once
if err != nil {
	log.Fatal(err)
}
```

The download is about 2.3 GB for Large and 0.5 GB for Small. `Setup` prints nothing; it fails
with the error of the download if the network is not available and the files are missing.

To fetch a model without the library, for example on a build server, use the CLI with the same
revision and write the package to a directory of your choice:

```bash
gopher-embed fetch -revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e -out models/bge-reranker-v2-m3 BAAI/bge-reranker-v2-m3
gopher-embed fetch -revision 1427fd652930e4ba29e8149678df786c240d8825 -out models/mmarco-mminilmv2-l12-h384-v1 cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
```

If the directory holds another commit, `Setup` downloads the pinned commit into it and
replaces the files.

If the files are in another place, `rerank.Load(dir)` reads a package directory without any
network access. It needs `config.json`, `model.safetensors` and `tokenizer.json`.

## 3. Score candidates

```go
passages := []string{
	"Der ICE braucht von Berlin nach München etwa vier Stunden und dreißig Minuten.",
	"Schurwolle stammt von Schafen und eignet sich gut für warme Winterpullover.",
}
scores, err := r.Score(ctx, "Wie lange dauert die Bahnfahrt von Berlin nach München?", passages)
// scores[i] belongs to passages[i]; a higher score means more relevant.
```

- A score depends only on its own pair, so the same passage gets the same score in any list.
- Scores are comparable for one query. Do not compare scores of different queries, and do not
  compare Large with Small.
- Passages longer than the model's maximum length are truncated.
- `Score` is safe for concurrent use. An empty list gives an empty result.

## 4. Test status

The models were tested with exactly the two revisions above. The logits of the Go implementation
match transformers within 1e-4 on six German (query, passage) pairs
(`testdata/reference/rerank/`, `TestReferenceRerankModels`). The reference values come from
`scripts/experiment/rerank/reference.py`, which runs once on a developer machine; CI does not
run Python.

Tests that need a model skip if the model is not in the Hugging Face cache, and fail in CI when
`GOPHER_EMBED_REQUIRE_MODELS` is set.

Not covered: BERT-based cross-encoders (their heads are not loaded yet), other sizes, and
quantized weights for rerankers.
