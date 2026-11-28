# ADR-020: NLI package and deferred reranker

Status: accepted (2026-11-28); the deferral of `rerank` is superseded by ADR-021

## Context

v0.10 asks for `rerank` and `nli` (RNK-001–003, RNK-010–013). ADR-019 added the
DeBERTa-v2 classification head to package encoder. The NLI model of OFE-04
(mDeBERTa-v3, three labels) is the first checkpoint that uses it.

A reranker (RNK-001) is a cross-encoder with a single relevance output. Only
DeBERTa heads are loaded so far. Loading BERT or XLM-R heads needs a
cross-encoder checkpoint, and none has been chosen yet.

## Decision

- **Package `nli`** wraps `encoder.Model` and `tokenize.Tokenizer`.
  `nli.Load(dir)` requires a classification head (`ErrNoClassifier` otherwise).
  The tokenizer truncates pairs to the model's maximum length.
  `Classify` and `ClassifyBatch` return a `Result` with the highest label and
  one probability per label (RNK-012). Labels come from `id2label`, so the
  package does not hard-code the names.
- **Package `rerank` is deferred.** It needs a decision on a cross-encoder
  checkpoint (RNK-001) and the BERT/XLM-R head loading that goes with it.
  Until then, the DeBERTa head is not used for reranking, since the NLI model
  is not trained for relevance scoring.

## Consequences

- `nli` gives the premise/hypothesis API for urbs42 (RNK-011): checking a claim
  against a fact in three probabilities.
- Batching and determinism are inherited from `encoder`: a pair gets the same
  probabilities alone and in a batch (ENC-020).
- v0.10 is not complete until `rerank` is built. This needs a model choice from
  the client.
