# ADR-021: XLM-R classification head, fetch package and two rerankers

Status: accepted (2026-11-28)

## Context

ADR-020 deferred `rerank` until a cross-encoder checkpoint was chosen and the
BERT or XLM-R head was loaded. The client chose two rerankers (RNK-001, MAY):

- `BAAI/bge-reranker-v2-m3` (large, XLM-R large, 568 M parameters, Apache-2.0),
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (small, XLM-R with 12 layers of
  width 384, 118 M parameters, Apache-2.0).

Both are `XLMRobertaForSequenceClassification` with one output. Their heads
are `RobertaClassificationHead`: the first token goes through `dense`, `tanh`
and `out_proj`. The earlier loader only read the DeBERTa head, so it could not
run them.

Downloading a model is needed in two places: the CLI `fetch` command and
applications that start a reranker. The download code lived in `cmd/`.

## Decision

- **XLM-R head in package encoder.** When `config.json` declares the XLM-R
  architecture and the checkpoint has `classifier.out_proj.weight`, the loader
  reads `classifier.dense` into the pooler slot and `classifier.out_proj` into
  the classifier slot. `Classify` applies `tanh` after the dense layer for
  XLM-R, as the reference head does, and the existing activation for
  DeBERTa. BERT heads are still ignored. The head is checked against the
  transformers logits in `encoder/rerank_reference_test.go` (1e-4).
- **Package fetch** (API-020) holds the download code: `Package` downloads a
  repository at a revision, and `Ensure` downloads only when the directory
  does not hold the pinned commit (checked against `fetch.json` and file
  sizes). Only the standard library is used. The CLI `fetch` command calls
  `fetch.Package`.
- **Package rerank** (RNK-001, RNK-002) has `Setup(ctx, root, size)` with
  `Large` and `Small`. Each size maps to one pinned repository and commit,
  downloaded with `fetch.Ensure` into `root/<model name>`. `Score` returns the
  single logit per passage. Passages are scored pairwise, so a score does not
  depend on the other passages in the call.
- **Reference data.** `scripts/experiment/rerank/reference.py` writes the
  token IDs and logits of six German pairs per model to
  `testdata/reference/rerank/`. Both models are tested with these values.

## Consequences

- A reranker is an explicit download. `Setup` fetches once; afterwards the
  library runs offline (NFA-031, LP-7).
- Pins live in two places: `rerank` (for production) and
  `internal/testcorpus` (for tests) must change together. The reference
  script carries the same revisions.
- **LP-7 is narrowed.** Until now only the command-line tool downloaded models.
  `fetch.Package`, `fetch.Ensure` and `rerank.Setup` download as well, but only
  when the application calls them. All other packages, and `rerank.Load`, never
  use the network. `docs/00-vision.md` and API-020 say so since v0.10.
- Two sizes only. A third model needs a new reference file and a new pin.
- BERT cross-encoders would need the same head code (`BertForSequenceClassification`
  uses `pooler` and `classifier`) and are not supported yet.
- Measured on German data, see `docs/guide-rerank.md`: Large is about four
  times slower per pair on CPU and scores higher on both test sets.
