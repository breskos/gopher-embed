#!/usr/bin/env python3
"""Compare cross-encoder rerankers on a German evaluation set (RNK-001 ff.).

Experiment only: Python runs on a developer machine, not in the library or in CI
(same rule as scripts/reference). Results decide which model `rerank` implements.

Input: a JSONL file, one query per line:

    {"query": "...", "candidates": [{"text": "...", "label": 0 or 1 or grade}, ...]}

Output: one JSON file with, per model, nDCG@10, MRR@10, and the mean time per
(query, candidate) pair, plus the scores so the Go implementation can be checked
against them later.

Usage (from the repository root):

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r scripts/experiment/rerank/requirements.txt
    python3 scripts/experiment/rerank/run.py data/rerank-de.jsonl out/rerank-results.json [MODEL ...]

Without MODEL arguments all models in MODELS run. Each model is downloaded from the
Hugging Face Hub on first use.
"""

import json
import math
import sys
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Architectures the Go encoder supports or will support (XLM-R and BERT heads are
# planned, see docs/adr/020). Licenses: see scripts/experiment/rerank/README.md.
MODELS = [
    "BAAI/bge-reranker-v2-m3",                         # Apache-2.0, XLM-R, 568M
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",      # Apache-2.0, XLM-R, small
    "unicamp-dl/mMiniLM-L6-v2-mmarco-v2",              # MIT, XLM-R-type, small
    "BAAI/bge-reranker-base",                          # MIT, XLM-R, mainly en/zh
    "amber-tech/bert-multilingual-passage-reranking-msmarco",  # Apache-2.0, mBERT
]

K = 10


def ndcg_at_k(scores, labels, k=K):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    dcg = sum((2 ** labels[i] - 1) / math.log2(r + 2) for r, i in enumerate(order))
    ideal = sorted(labels, reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(scores, labels, k=K):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    for r, i in enumerate(order):
        if labels[i] > 0:
            return 1.0 / (r + 1)
    return 0.0


def score_pairs(model, tok, pairs, batch_size=32):
    out = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            enc = tok([q for q, _ in batch], [d for _, d in batch],
                      padding=True, truncation=True, max_length=512, return_tensors="pt")
            logits = model(**enc).logits
            # One output: the relevance logit. Several outputs: last one, as sentence-transformers does.
            out.extend(logits[:, -1].float().tolist())
    return out


def run_model(name, rows):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    pairs, labels, spans = [], [], []
    for row in rows:
        start = len(pairs)
        for c in row["candidates"]:
            pairs.append((row["query"], c["text"]))
            labels.append(c["label"])
        spans.append((start, len(pairs)))
    t0 = time.perf_counter()
    scores = score_pairs(model, tok, pairs)
    elapsed = time.perf_counter() - t0
    ndcg, mrr = [], []
    for (s, e), row in zip(spans, rows):
        ndcg.append(ndcg_at_k(scores[s:e], labels[s:e]))
        mrr.append(mrr_at_k(scores[s:e], labels[s:e]))
    return {
        "model": name,
        "queries": len(rows),
        "pairs": len(pairs),
        "ndcg@10": sum(ndcg) / len(ndcg),
        "mrr@10": sum(mrr) / len(mrr),
        "seconds_per_pair": elapsed / len(pairs),
        "scores": scores,
        "torch": torch.__version__,
    }


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    data_path, out_path = argv[1], argv[2]
    models = argv[3:] or MODELS
    with open(data_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    results = []
    for name in models:
        print(f"== {name}", file=sys.stderr)
        results.append(run_model(name, rows))
        r = results[-1]
        print(f"   nDCG@10 {r['ndcg@10']:.4f}  MRR@10 {r['mrr@10']:.4f}  "
              f"{r['seconds_per_pair'] * 1000:.1f} ms/pair", file=sys.stderr)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"data": data_path, "results": results}, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
