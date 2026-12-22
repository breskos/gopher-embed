# 10 – Open questions

These points are not decided. Do not settle them silently: ask, or build them configurable.

| ID | Question | Options / status |
|---|---|---|
| OFE-01 | Default model | **Decided [E] 2026-11-27: `intfloat/multilingual-e5-small`** (roles query/passage, 512 tokens, MIT license, commercial use allowed; ADR-009) |
| OFE-02 | Name of the repository | Working name `gopher-embed` |
| OFE-03 | Go assembler for kernels | **Decided [E] 2026-11-27: pure Go, no assembler.** Target system is a Mac Studio or Mac mini (Apple Silicon, many cores); the speed gain does not justify the maintenance effort (ADR-008). Optional SIMD kernels without assembly: ADR-023. |
| OFE-04 | NLI model | **Decided [E] 2026-11-28: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`** (DeBERTa-v2 architecture, 279 M parameters). Reason: on the independent test PAWS-X (German, 2,000 pairs) F1 0.75 compared with 0.64 for `joeddav/xlm-roberta-large-xnli`; the XLM-R model had reached 99.4 % on XNLI because it knew the test pairs from training. Limitation: PAWS-X tests paraphrases, not three-class NLI; a second independent set is still missing. |
| OFE-05 | Index format | **Decided [E] 2026-11-27: directory with one file per namespace (per character) as the default.** One file per index remains selectable (ADR-014). |
| OFE-06 | Reducing the embedding dimension | Matryoshka truncation for models that support it (smaller index) |
| OFE-07 | Shared repository with gopher-learn | independent (current state) or later a shared umbrella repository |
| OFE-08 | Further languages for sentence splitting and patterns | **Decided [E] 2026-11-27: German and English.** The language rules are available as an exchangeable table; further languages can be added later. |
| OFE-09 | Training embeddings, batch and online | Goal named by the client on 2026-12-22, not decided. Options and questions in `docs/13-training-notes.md`. |
