# gopher-embed – Instructions for the coding agent

gopher-embed is a pure-Go library for text embeddings and text tools: tokenizer,
encoder inference, vector index, selection under a token budget, name recognition and
extractive summarization. It runs entirely in-process, without cgo, without a GPU and without
external services.

It is the sister library of [gopher-learn](https://github.com/breskos/gopher-learn):
gopher-embed turns text into vectors and finds similar items, gopher-learn trains classifiers and
regressors on top of them. The first consumer is the life simulation urbs42.

These documents are the result of requirements engineering. Build the library on their basis.

## Reading order

1. `docs/00-vision.md` – goal, scope, guiding principles, glossary
2. `docs/01-tokenize.md` – tokenizer
3. `docs/02-encoder.md` – embedding inference
4. `docs/03-index.md` – vector index
5. `docs/04-select.md` – scoring, selection, budget, semantic cache
6. `docs/05-match.md` – name and pattern recognition
7. `docs/06-summarize.md` – sentence splitting, grouping, extractive summarization
8. `docs/07-rerank-nli.md` – cross-encoder and entailment model (extension)
9. `docs/08-api-and-integration.md` – public API, CLI, model management, integration into urbs42
10. `docs/09-non-functional.md` – performance, robustness, tests, license
11. `docs/10-open-questions.md` – open questions
12. `docs/11-roadmap.md` – milestones
13. `docs/12-execution-plan.md` – execution plan: findings, decisions needed, work packages per milestone

## Marking of requirements

- Every requirement has an ID (e.g. `ENC-012`). Refer to it in code comments, commits and tests.
- Priority: **MUST** (core), **SHOULD** (important, but can be postponed), **MAY** (extension).
- **[E]** = explicitly decided by the client. Do not change without asking.
- **[V]** = proposal from the requirements analysis. May be adjusted with a stated reason.

## Working method

- Work incrementally along `docs/11-roadmap.md`. Every milestone is runnable, tested and documented.
- Do not decide open points from `docs/10-open-questions.md` silently. Ask, or make them configurable.
- Record architecture decisions briefly in `docs/adr/NNN-title.md` (context, decision, consequences).
- Correctness is measured against reference implementations (Hugging Face `tokenizers`,
  `sentence-transformers`). Reference values are generated once in Python and checked in as test data;
  Python does not run at runtime or in CI.
- If a requirement is not technically sensible, say so and propose an alternative.
- All documentation, code, identifiers and text in this repository are in English. Examples
  that are about German text may keep their German words, but their description is in English.

## Guiding principles (short version, details in 00-vision.md)

1. Pure Go, no dependencies outside the standard library, no cgo.
2. Results are reproducible: same input, same model, same output.
3. Derived data (vectors, indexes) can always be recomputed from the source texts.
4. Every package is usable on its own.
5. No network access at runtime of the library.
