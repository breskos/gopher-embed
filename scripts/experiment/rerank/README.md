# Reranker experiment (RNK-001 ff., ADR-020)

Question: which cross-encoder should `rerank` implement? The candidates are compared on
German relevance ranking. Licenses and architectures were read from the Hugging Face Hub API
on 2026-11-28; re-check the model card before adopting a model.

## Candidates

| Model | License | Architecture | Size | Languages | Go encoder support | Status |
|---|---|---|---|---|---|---|
| `BAAI/bge-reranker-v2-m3` | Apache-2.0 | XLM-R (`XLMRobertaForSequenceClassification`) | ~568M | multilingual | XLM-R encoder exists, classifier head needed | in run |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Apache-2.0 | XLM-R | small (12 layers, 384) | includes de | XLM-R encoder exists, head needed | in run |
| `unicamp-dl/mMiniLM-L6-v2-mmarco-v2` | MIT | XLM-R type | small (6 layers) | multilingual (mMARCO) | head needed | in run |
| `BAAI/bge-reranker-base` | MIT | XLM-R | base | mainly en, zh | head needed | in run, expected weak on German |
| `amber-tech/bert-multilingual-passage-reranking-msmarco` | Apache-2.0 | BERT (mBERT) | base | multilingual | BERT encoder exists, head needed | in run |
| `BAAI/bge-reranker-large` | MIT | XLM-R | large | mainly en, zh | head needed | not run (same family as base) |
| `Alibaba-NLP/gte-multilingual-reranker-base` | Apache-2.0 | `GteForSequenceClassification` (custom) | base | multilingual | new architecture | not run, needs a new architecture |
| `mixedbread-ai/mxbai-rerank-base-v1` / `-large-v1` | Apache-2.0 | DeBERTa-v2 | base / large | en | supported (ADR-019) | not run, English only |
| `damon6/reranker-cross-electra-ms-marco-german-uncased-shop_api_v3-bce` | Apache-2.0 | ELECTRA | ~111M | de | new architecture | not run, 9 downloads |
| `sp-embraceable/reranker-ModernBERT-base-german-rag-pair-hard-negativemine` | Apache-2.0 | ModernBERT | ~396M | de | new architecture | not run, 32 downloads |
| `syntriq/lupe-german-reranker-small` | Apache-2.0 | ModernBERT | ~141M | de | new architecture | not run |
| `Qwen/Qwen3-Reranker-0.6B` | Apache-2.0 | causal LM (`Qwen3ForCausalLM`) | 0.6B | multilingual | not an encoder | not run, LLM scoring |
| `BAAI/bge-reranker-v2-gemma` | tagged Apache-2.0 (check: Gemma-based) | causal LM | large | multilingual | not an encoder | not run |

Excluded:

- `jinaai/jina-reranker-v2-base-multilingual`: CC-BY-NC-4.0, no commercial use.
- `cross-encoder/ms-marco-MiniLM-L6-v2`: Apache-2.0, but English only.
- `nreimers/mmarco-mMiniLMv2-L6-H384-v1`: no license tag on the Hub; not run until clarified.
- `svalabs/cross-english-german-reranker`: the Hub API returns no repository (401). Not found.
- `cross-encoder/mmarco-mMiniLMv2-L6-H384-v1`: not found under this name. The L6 variant is `nreimers/...` above.

## Evaluation data (open)

No German relevance-labelled set is in the repository yet. Requirements for the set:

- Not in any model's training data. The mMARCO models are trained on mMARCO, so mMARCO dev
  results would be inflated. The same problem made the XLM-R NLI model look better than it is
  (ADR-019 and the handover).
- Graded or binary relevance per query, with several candidates per query, including hard negatives.
- Redistributable license, or a local generation script.

Open decision for the client: which German set to use. Candidates to check: GermanQuAD (license?),
or a set created from German documents of urbs42. This needs a decision, see the report.

## Metrics

- nDCG@10 and MRR@10 per query, averaged. Binary or graded labels (gain 2^grade − 1).
- Seconds per (query, candidate) pair on the target Mac, measured in Go later (NFA-010 targets).
- Scores are stored per pair, so the Go implementation can be checked against the Python ones.

## Running

See the usage in `run.py`. Input: `data/rerank-de.jsonl`, one query per line:

```json
{"query": "...", "candidates": [{"text": "...", "label": 1}, {"text": "...", "label": 0}]}
```

The Python run was done for both rerankers on the PAWS-X and GermanDPR sets (see the numbers in
`docs/guide-rerank.md`). The evaluation data itself is not in the repository.
