#!/usr/bin/env python3
"""Generate reference values for gopher-embed tests (TOK-030, ENC-050, ENC-051, ENC-052).

Python runs only here, once, on a developer machine. The outputs are checked
in under testdata/ and Go tests compare against them. CI never runs Python.

Usage (from the repository root):

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r scripts/reference/requirements.txt
    python3 scripts/reference/generate.py tinymodel        # testdata/tinymodel (no download)
    python3 scripts/reference/generate.py tokenize         # testdata/reference/tokenize (downloads tokenizers)
    python3 scripts/reference/generate.py embed            # testdata/reference/embed (downloads models)

Formats are described in docs/adr/006-reference-data.md.
"""

import argparse
import gzip
import json
import os
import platform
import sys

# Tokenizer parallelism changes nothing in the results but warns after fork.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CORPUS = os.path.join(ROOT, "testdata", "de", "corpus.jsonl")
SIMILARITY = os.path.join(ROOT, "testdata", "de", "similarity.jsonl")

# Candidate models (ENC-060 – ENC-062). Revisions are pinned so the reference
# values never change silently (LP-4, LP-5).
MODELS = {
    "multilingual-e5-small": {
        "repo": "intfloat/multilingual-e5-small",
        "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    },
    "paraphrase-multilingual-minilm-l12-v2": {
        "repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    },
}


def versions():
    import numpy, safetensors, tokenizers, torch, transformers, sentence_transformers

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "safetensors": safetensors.__version__,
        "tokenizers": tokenizers.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def case_text(case):
    """Return the case input as str, mirroring internal/testcorpus.Case.Bytes.

    Invalid UTF-8 is decoded with U+FFFD replacement characters, because the
    Python tokenizers API only accepts str. The Go tokenizer must do the same
    (TOK-032).
    """
    if case.get("hex"):
        raw = bytes.fromhex(case["hex"])
    else:
        raw = case["text"].encode("utf-8")
    raw = raw * max(1, case.get("repeat", 0))
    return raw.decode("utf-8", errors="replace")


def corpus():
    return [(c["id"], case_text(c)) for c in read_jsonl(CORPUS)]


def training_texts():
    texts = [t for _, t in corpus()]
    for tr in read_jsonl(SIMILARITY):
        texts += [tr["query"], tr["similar"], tr["dissimilar"]]
    return texts


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def write_jsonl_gz(path, meta, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # mtime=0 keeps the file byte-identical across runs.
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write((json.dumps({"meta": meta}, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        for row in rows:
            gz.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def write_f32_gz(path, matrix):
    import numpy as np

    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = np.ascontiguousarray(matrix, dtype="<f4").tobytes()
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(data)


# --- tokenize ----------------------------------------------------------------


def tokenize_rows(tok):
    tok.no_truncation()
    tok.no_padding()
    rows = []
    for case_id, text in corpus():
        enc = tok.encode(text)
        rows.append(
            {
                "id": case_id,
                "ids": enc.ids,
                "tokens": enc.tokens,
                "type_ids": enc.type_ids,
                "attention_mask": enc.attention_mask,
                # Python tokenizers reports offsets in Unicode code points.
                "offsets": [list(o) for o in enc.offsets],
            }
        )
    return rows


def cmd_tokenize(args):
    from tokenizers import Tokenizer

    out = os.path.join(ROOT, "testdata", "reference", "tokenize")
    for slug, m in MODELS.items():
        tok = Tokenizer.from_pretrained(m["repo"], revision=m["revision"])
        meta = {"model": m["repo"], "revision": m["revision"], "offset_unit": "codepoint", "versions": versions()}
        write_jsonl_gz(os.path.join(out, slug + ".jsonl.gz"), meta, tokenize_rows(tok))
        print("wrote", slug)
    # Tiny tokenizers checked in under testdata/tinymodel.
    for name in ("wordpiece", "unigram"):
        path = os.path.join(ROOT, "testdata", "tinymodel", name, "tokenizer.json")
        if not os.path.exists(path):
            print("skip tiny", name, "(run 'tinymodel' first)")
            continue
        tok = Tokenizer.from_file(path)
        meta = {"model": "tiny-" + name, "offset_unit": "codepoint", "versions": versions()}
        write_jsonl_gz(os.path.join(out, "tiny-" + name + ".jsonl.gz"), meta, tokenize_rows(tok))
        print("wrote tiny", name)


# --- embed -------------------------------------------------------------------


def embed_reference(st, out_dir, meta):
    import numpy as np

    ids, texts = zip(*corpus())
    vecs = st.encode(list(texts), batch_size=8, convert_to_numpy=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype=np.float32)
    meta = dict(meta)
    meta.update(
        {
            "ids": list(ids),
            "dim": int(vecs.shape[1]),
            "count": int(vecs.shape[0]),
            "max_seq_length": int(st.max_seq_length),
            "modules": [type(m).__name__ for m in st],
            "versions": versions(),
            "vectors_file": "vectors.f32.gz",
            "vectors_layout": "row-major float32 little-endian, one row per id",
        }
    )
    write_f32_gz(os.path.join(out_dir, "vectors.f32.gz"), vecs)
    write_json(os.path.join(out_dir, "meta.json"), meta)


def cmd_embed(args):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    torch.set_num_threads(1)
    for slug, m in MODELS.items():
        st = SentenceTransformer(m["repo"], revision=m["revision"], device="cpu")
        st.eval()
        out = os.path.join(ROOT, "testdata", "reference", "embed", slug)
        # Texts are embedded without role prefix; prefixes are tested separately
        # in Go by prepending them to the corpus text (ENC-030).
        embed_reference(st, out, {"model": m["repo"], "revision": m["revision"]})
        print("wrote", slug)


# --- tinymodel ---------------------------------------------------------------


def ranked(counter, limit):
    """Most frequent keys first, ties broken alphabetically (deterministic)."""
    return [k for k, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


def build_wordpiece(texts):
    """Build a small WordPiece tokenizer deterministically.

    The trainers in tokenizers break ties in hash-map order, so their output
    changes from run to run. A hand-built vocabulary from word and suffix
    counts is stable and still exercises greedy longest-match WordPiece.
    """
    from collections import Counter
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

    norm = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=False, lowercase=False)
    pre = pre_tokenizers.BertPreTokenizer()
    words = Counter()
    for t in texts:
        for w, _ in pre.pre_tokenize_str(norm.normalize_str(t)):
            words[w] += 1
    chars = sorted({c for w in words for c in w})
    suffixes = Counter()
    for w, n in words.items():
        for k in range(2, 5):
            if len(w) > k:
                suffixes["##" + w[-k:]] += n
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab += chars + ["##" + c for c in chars]
    vocab += ranked(Counter({w: n for w, n in words.items() if n >= 2 and len(w) > 1}), 150)
    vocab += ranked(Counter({s: n for s, n in suffixes.items() if n >= 3}), 80)
    vocab = list(dict.fromkeys(vocab))
    ids = {t: i for i, t in enumerate(vocab)}

    tok = Tokenizer(models.WordPiece(vocab=ids, unk_token="[UNK]", max_input_chars_per_word=100))
    tok.normalizer = norm
    tok.pre_tokenizer = pre
    tok.post_processor = processors.BertProcessing(("[SEP]", ids["[SEP]"]), ("[CLS]", ids["[CLS]"]))
    tok.decoder = decoders.WordPiece()
    return tok


def build_unigram(texts):
    """Build a small Unigram (SentencePiece-style) tokenizer deterministically.

    Pieces are all characters plus frequent substrings of the pre-tokenized
    words; scores are log relative frequencies, so Viterbi has real choices.
    """
    import math
    from collections import Counter
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

    norm = normalizers.NFKC()
    pre = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
    words = Counter()
    for t in texts:
        for w, _ in pre.pre_tokenize_str(norm.normalize_str(t)):
            words[w] += 1
    chars = Counter()
    subs = Counter()
    for w, n in words.items():
        for c in w:
            chars[c] += n
        for k in range(2, 7):
            for i in range(len(w) - k + 1):
                subs[w[i : i + k]] += n
    kept = ranked(Counter({s: n for s, n in subs.items() if n >= 3}), 250)
    counts = {c: n for c, n in chars.items()}
    counts.update({s: subs[s] for s in kept})
    total = sum(counts.values())
    pieces = sorted(((p, math.log(n / total)) for p, n in counts.items()), key=lambda ps: (-ps[1], ps[0]))
    specials = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
    vocab = specials + pieces

    tok = Tokenizer(models.Unigram(vocab, 3, False))
    tok.normalizer = norm
    tok.pre_tokenizer = pre
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tok.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
    return tok


def cmd_tinymodel(args):
    import torch
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    from sentence_transformers import SentenceTransformer, models

    torch.set_num_threads(1)
    base = os.path.join(ROOT, "testdata", "tinymodel")
    texts = training_texts()

    # Unigram tokenizer (same model type as XLM-R, without Precompiled normalizer).
    os.makedirs(os.path.join(base, "unigram"), exist_ok=True)
    build_unigram(texts).save(os.path.join(base, "unigram", "tokenizer.json"))

    # WordPiece tokenizer and a 2-layer BERT model (ENC-052).
    wp = build_wordpiece(texts)
    model_dir = os.path.join(base, "wordpiece")
    os.makedirs(model_dir, exist_ok=True)
    wp_path = os.path.join(model_dir, "tokenizer.json")
    wp.save(wp_path)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=wp_path, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]"
    )
    hf_tok.model_max_length = 128
    hf_tok.save_pretrained(model_dir)

    torch.manual_seed(42)
    config = BertConfig(
        vocab_size=wp.get_vocab_size(),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
        type_vocab_size=2,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        pad_token_id=0,
    )
    model = BertModel(config)
    with torch.no_grad():
        # Non-trivial values everywhere, so a wrongly loaded tensor shows up.
        for name, p in model.named_parameters():
            if "LayerNorm.weight" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.1)
            # Round to float16 so the stored f16 weights reproduce the
            # float32 computation exactly (ENC-010).
            p.copy_(p.half().float())
    model.half().save_pretrained(model_dir, safe_serialization=True)

    # sentence-transformers configuration, written by hand so that saving
    # does not rewrite the weights as float32.
    write_json(os.path.join(model_dir, "modules.json"), [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    ])
    write_json(os.path.join(model_dir, "sentence_bert_config.json"), {"max_seq_length": 128, "do_lower_case": False})
    write_json(os.path.join(model_dir, "1_Pooling", "config.json"), {
        "word_embedding_dimension": 32,
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    })

    # Reference: load in float32 exactly like a user would.
    word = models.Transformer(model_dir, max_seq_length=128)
    pool = models.Pooling(32, pooling_mode="mean")
    st = SentenceTransformer(modules=[word, pool], device="cpu")
    st.eval()
    embed_reference(st, os.path.join(model_dir, "reference"), {"model": "tiny-wordpiece-bert"})

    # Token-level hidden states for two short cases, to debug layer by layer.
    hidden = {}
    for case_id, text in corpus()[:2]:
        enc = hf_tok(text, return_tensors="pt")
        with torch.no_grad():
            out = word.auto_model(**enc, output_hidden_states=True)
        hidden[case_id] = {
            "input_ids": enc["input_ids"][0].tolist(),
            "hidden_states": [h[0].tolist() for h in out.hidden_states],
        }
    write_json(os.path.join(model_dir, "reference", "hidden_states.json"), {"versions": versions(), "cases": hidden})
    print("wrote", model_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tinymodel", help="create the tiny test model and its reference values")
    sub.add_parser("tokenize", help="tokenizer references for candidate and tiny tokenizers")
    sub.add_parser("embed", help="embedding references for candidate models")
    args = p.parse_args()
    {"tinymodel": cmd_tinymodel, "tokenize": cmd_tokenize, "embed": cmd_embed}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
