#!/usr/bin/env python3
"""Reference values for the rerank package (RNK-001, ADR-021).

For each reranker, tokenize a few German (query, passage) pairs as a pair
(<s> query </s></s> passage </s> for XLM-R), run AutoModelForSequenceClassification
and write the token IDs and logits. The Go tests in encoder and rerank compare
against the output within 1e-4. Python runs only here, once, on a developer
machine; CI never runs it.

Usage (from the repository root):

    python3 scripts/experiment/rerank/reference.py [slug ...]

Needs torch and the transformers version recorded in the output's meta.
Output: testdata/reference/rerank/<slug>.json
"""

import json
import os
import platform
import sys

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(ROOT, "testdata", "reference", "rerank")

# Pinned revisions (LP-4, LP-5): the reference values never change silently.
MODELS = {
    "bge-reranker-v2-m3": {
        "repo": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    },
    "mmarco-mminilmv2-l12-h384-v1": {
        "repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "revision": "1427fd652930e4ba29e8149678df786c240d8825",
    },
}

# Six short German (query, passage) pairs. Two are relevant, four are not, so
# the logits differ in sign and size. Passages contain umlauts and punctuation
# to exercise the tokenizer.
PAIRS = [
    (
        "Wie lange dauert die Bahnfahrt von Berlin nach München?",
        "Der ICE braucht von Berlin nach München etwa vier Stunden und dreißig Minuten.",
    ),
    (
        "Wie lange dauert die Bahnfahrt von Berlin nach München?",
        "Schurwolle stammt von Schafen und eignet sich gut für warme Winterpullover.",
    ),
    (
        "Welche Zutaten braucht man für Pfannkuchen?",
        "Für den Teig werden Mehl, Milch, Eier und eine Prise Salz verrührt.",
    ),
    (
        "Welche Zutaten braucht man für Pfannkuchen?",
        "Die Zugspitze ist mit 2962 Metern der höchste Berg Deutschlands.",
    ),
    (
        "Wann wurde die Berliner Mauer geöffnet?",
        "Am 9. November 1989 öffnete die DDR-Regierung die Grenzübergänge in Berlin.",
    ),
    (
        "Wann wurde die Berliner Mauer geöffnet?",
        "Der Rhein fließt von den Alpen durch Deutschland bis in die Nordsee.",
    ),
]


def versions():
    import tokenizers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
    }


def run(slug, spec):
    tok = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["repo"], revision=spec["revision"]
    )
    model.eval()
    # The weights of from_pretrained stay memory-mapped to the cache files.
    # On this machine a forward pass on them raised SIGBUS, so copy them
    # into ordinary memory first. The values are unchanged.
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.clone()
    pairs = []
    with torch.no_grad():
        for query, passage in PAIRS:
            enc = tok(query, passage)
            out = model(
                input_ids=torch.tensor([enc["input_ids"]]),
                attention_mask=torch.tensor([enc["attention_mask"]]),
            )
            logits = out.logits[0].float().tolist()
            pairs.append(
                {
                    "query": query,
                    "passage": passage,
                    "ids": enc["input_ids"],
                    "logits": logits,
                }
            )
    doc = {
        "meta": {
            "model": spec["repo"],
            "revision": spec["revision"],
            "num_labels": model.config.num_labels,
            "architecture": model.config.architectures[0],
            "versions": versions(),
        },
        "pairs": pairs,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, slug + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{slug}: {len(pairs)} pairs -> {path}")
    for p in pairs:
        print(f"  {p['logits']}")


def main():
    # Optional slugs on the command line run only those models.
    wanted = sys.argv[1:] or list(MODELS)
    for slug in wanted:
        run(slug, MODELS[slug])


if __name__ == "__main__":
    main()
