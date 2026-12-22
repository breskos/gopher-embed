# 13 – Notes: training embeddings (not decided)

Status: 2026-12-22. Notes for a later discussion. Nothing here is a requirement
or a decision.

## Goal of the client

gopher-embed should be able to train embeddings itself: in batch, and also
online, with drift handling. The core is optimized first (ADR-023).

This touches a non-goal of `00-vision.md` ("No training of encoders") and the
split of work with gopher-learn. Both have to be changed on purpose.

## Possible stages

| Stage | What is trained | Batch | Online | Effort |
|---|---|---|---|---|
| 1. Adapter | A small matrix on top of the frozen encoder's vectors | yes | yes | small |
| 2. Encoder fine-tuning | Low-rank updates (LoRA) or the last layers | yes | not advised | large: backward pass through the transformer |
| 3. Own model from scratch | Small static word vectors | yes | possible | medium |

Pretraining a transformer such as e5 on a CPU is not realistic.

## The main problem of online learning: stored vectors

When the model changes, all stored vectors no longer fit (LP-5). Options:

- **Adapter on queries only:** the index stays as it is. Simplest and safest.
- **Adapter on both sides:** keep the original vectors and recompute the adapted
  ones. This is one matrix product, without embedding the texts again. It costs
  memory for the second copy, and approximate graphs must be rebuilt.
- **Changed encoder:** all texts must be embedded again. Hence the proposal: online
  learning changes the adapter only, never the encoder.

Every adapter version needs its own model ID, for example base ID plus adapter
hash, so that vectors are never mixed.

## Parts of an online loop

1. **Signal:** pairs of query and correct hit, ranked feedback, or clicks.
2. **Loss:** contrastive with negatives from the batch, plus hard negatives from
   the index.
3. **Update:** small steps, with a pull towards the identity matrix so the adapter
   cannot run away.
4. **Forgetting:** a replay buffer with old examples, mixed into every step.
5. **Drift detection:** watch the hit quality and the distribution of similarities.
   Drift can mean new topics (inputs change) or a new meaning of "relevant"
   (labels change); the reactions differ.
6. **Gate:** a new version goes live only if it is not worse on a fixed held-out set.
7. **Rollback:** keep the previous versions and switch atomically.
8. **Reproducibility (LP-4):** seeded, ordered updates; a log of the examples makes
   every version recomputable.

## What exists already

gopher-learn has drift detectors (ADWIN, Page-Hinkley) and an `online` package.
gopher-embed must not depend on it (LP-1, API-030). Options: the application
connects both, gopher-embed defines a small interface for a detector, or the
adapter training lives in gopher-learn.

## Open questions

- Which data exists: labelled pairs, user feedback, or only raw text? From urbs42?
- Adapt an existing model, or own embeddings from scratch?
- What does "better" mean: which test set and metric decide?
- How fast must online learning react: per example, per minute, per night?
- One adapter for all, or one per character or namespace?
- Where is the line to gopher-learn?

## Proposed order

1. A measurement base for retrieval quality on German data. A first one exists: 860
   paraphrase queries over 3,756 sentences (`docs/performance.md`). Real questions with
   passages are missing.
2. Adapter, batch
3. Adapter, online, with drift detection, gate and rollback
4. Encoder fine-tuning, if the adapter is not enough
