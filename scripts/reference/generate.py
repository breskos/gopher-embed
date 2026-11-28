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
    python3 scripts/reference/generate.py loaders          # vocab.txt / SentencePiece / GPT-2 references
    python3 scripts/reference/generate.py nli              # tiny DeBERTa + mDeBERTa NLI references (downloads)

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


def enc_row(enc, **extra):
    row = {
        "ids": enc.ids,
        "tokens": enc.tokens,
        "type_ids": enc.type_ids,
        "attention_mask": enc.attention_mask,
        # Python tokenizers reports offsets in Unicode code points.
        "offsets": [list(o) for o in enc.offsets],
    }
    row.update(extra)
    return row


def tokenize_rows(tok):
    tok.no_truncation()
    tok.no_padding()
    rows = []
    for case_id, text in corpus():
        enc = tok.encode(text)
        rows.append(enc_row(enc, id=case_id, decoded=tok.decode(enc.ids)))
    return rows


def pair_rows(tok):
    """Pairs, truncation and padding (TOK-021 – TOK-023)."""
    rows = []
    triples = read_jsonl(SIMILARITY)
    texts = [t for _, t in corpus()]
    tok.no_padding()
    for tr in triples:
        tok.no_truncation()
        rows.append(enc_row(tok.encode(tr["query"], tr["similar"]), id=tr["id"] + "/pair"))
        for max_len, strategy in ((12, "longest_first"), (7, "longest_first"), (14, "only_second")):
            tok.enable_truncation(max_length=max_len, strategy=strategy)
            try:
                enc = tok.encode(tr["query"], tr["similar"])
            except Exception as e:  # strategy cannot satisfy max_length
                rows.append({"id": "%s/pair/%s/%d" % (tr["id"], strategy, max_len), "error": str(e)})
                continue
            rows.append(enc_row(enc, id="%s/pair/%s/%d" % (tr["id"], strategy, max_len)))
        tok.enable_truncation(max_length=8)
        rows.append(enc_row(tok.encode(tr["query"]), id=tr["id"] + "/single/8"))
    tok.no_truncation()
    pad_id, pad_token = None, None
    for cand in ("<pad>", "[PAD]", "<|endoftext|>"):
        if tok.token_to_id(cand) is not None:
            pad_id, pad_token = tok.token_to_id(cand), cand
            break
    tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
    for i, enc in enumerate(tok.encode_batch(texts[:6])):
        rows.append(enc_row(enc, id="batch/%d" % i))
    tok.no_padding()
    return rows


def component_configs():
    """Synthetic tokenizers that combine components the candidate models do
    not use, so every supported component is checked against tokenizers."""
    from tokenizers import Tokenizer

    base = os.path.join(ROOT, "testdata", "tinymodel")
    wp = json.load(open(os.path.join(base, "wordpiece", "tokenizer.json"), encoding="utf-8"))
    uni = json.load(open(os.path.join(base, "unigram", "tokenizer.json"), encoding="utf-8"))
    specials = [
        {"id": 0, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<unk>", "single_word": False, "lstrip": True, "rstrip": True, "normalized": False, "special": True},
    ]
    configs = {
        "bert-lowercase": dict(wp, normalizer={"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True, "strip_accents": None, "lowercase": True}),
        "nfd-strip-lower": dict(wp, normalizer={"type": "Sequence", "normalizers": [{"type": "NFD"}, {"type": "StripAccents"}, {"type": "Lowercase"}]},
                                pre_tokenizer={"type": "WhitespaceSplit"}),
        "nfc-prepend-first": dict(uni, normalizer={"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Prepend", "prepend": "\u2581"}]},
                                  pre_tokenizer={"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": False}),
        "nfkd-replace": dict(uni, normalizer={"type": "Sequence", "normalizers": [{"type": "NFKD"}, {"type": "Replace", "pattern": {"String": "e"}, "content": "EE"}]}),
        "roberta-added": dict(uni, added_tokens=specials,
                              post_processor={"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0], "trim_offsets": False, "add_prefix_space": False}),
    }
    out = {name: (json.dumps(cfg, ensure_ascii=False), Tokenizer.from_str(json.dumps(cfg))) for name, cfg in configs.items()}
    for name, tok in bpe_configs().items():
        out[name] = (tok.to_str(), tok)
    return out


def bytes_to_unicode():
    """GPT-2's byte alphabet, ordered by byte value."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


def learn_bpe(words, n_merges, prefix=""):
    """Learn BPE merges deterministically: the most frequent pair wins, ties
    go to the smallest pair. words maps symbol tuples to counts."""
    from collections import Counter

    words = dict(words)
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, n in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += n
        if not pairs:
            break
        (a, b), _ = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        new = a + b[len(prefix):]
        merges.append((a, b, new))
        merged = {}
        for w, n in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            merged[tuple(out)] = merged.get(tuple(out), 0) + n
        words = merged
    return merges


def bpe_configs():
    """Synthetic BPE tokenizers (TOK-014): byte-level like GPT-2 and RoBERTa,
    with prefix/suffix and unknown tokens, and with byte fallback."""
    from collections import Counter
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

    texts = training_texts()
    configs = {}

    def vocab_of(base, merges):
        toks = list(dict.fromkeys(base + [m[2] for m in merges]))
        return {t: i for i, t in enumerate(toks)}

    # Byte-level, GPT-2 style.
    pre = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words = Counter(tuple(w) for t in texts for w, _ in pre.pre_tokenize_str(t))
    merges = learn_bpe(words, 400)
    alphabet = bytes_to_unicode()
    tok = Tokenizer(models.BPE(vocab=vocab_of(alphabet, merges), merges=[(a, b) for a, b, _ in merges]))
    tok.pre_tokenizer = pre
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=True)
    tok.add_special_tokens(["<|endoftext|>"])
    configs["bpe-gpt2"] = tok

    # Byte-level, RoBERTa style: prefix space, <s> </s>, <mask> with lstrip.
    pre = pre_tokenizers.ByteLevel(add_prefix_space=True)
    words = Counter(tuple(w) for t in texts for w, _ in pre.pre_tokenize_str(t))
    merges = learn_bpe(words, 300)
    ids = vocab_of(["<s>", "<pad>", "</s>", "<unk>"] + alphabet, merges)
    ids["<mask>"] = len(ids)
    tok = Tokenizer(models.BPE(vocab=ids, merges=[(a, b) for a, b, _ in merges]))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.RobertaProcessing(("</s>", ids["</s>"]), ("<s>", ids["<s>"]), trim_offsets=True, add_prefix_space=True)
    tok.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>", AddedToken("<mask>", lstrip=True)])
    configs["bpe-roberta"] = tok

    # Characters with ## prefix and </w> suffix, unknown characters fused.
    pre = pre_tokenizers.WhitespaceSplit()
    norm = normalizers.Lowercase()
    raw = Counter(w for t in texts for w, _ in pre.pre_tokenize_str(norm.normalize_str(t)))
    chars = Counter(c for w, n in raw.items() for c in w for _ in range(n))
    keep = set(ranked(chars, 40))

    def symbols(w):
        out = []
        for i, c in enumerate(w):
            sym = ("##" if i else "") + c + ("</w>" if i == len(w) - 1 else "")
            out.append(sym)
        return tuple(out)

    words = Counter()
    for w, n in raw.items():
        if all(c in keep for c in w):
            words[symbols(w)] += n
    base = ["[UNK]"] + sorted({s for w in words for s in w})
    merges = learn_bpe(words, 250, prefix="##")
    tok = Tokenizer(models.BPE(vocab=vocab_of(base, merges), merges=[(a, b) for a, b, _ in merges], unk_token="[UNK]",
                               continuing_subword_prefix="##", end_of_word_suffix="</w>", fuse_unk=True))
    tok.normalizer = norm
    tok.pre_tokenizer = pre
    configs["bpe-suffix"] = tok

    # Metaspace with byte fallback for rare characters (Llama style).
    pre = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
    raw = Counter(w for t in texts for w, _ in pre.pre_tokenize_str(t))
    chars = Counter(c for w, n in raw.items() for c in w for _ in range(n))
    keep = set(ranked(chars, 50))
    words = Counter()
    for w, n in raw.items():
        if all(c in keep for c in w):
            words[tuple(w)] += n
    base = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % b for b in range(256)] + sorted(keep)
    merges = learn_bpe(words, 250)
    tok = Tokenizer(models.BPE(vocab=vocab_of(base, merges), merges=[(a, b) for a, b, _ in merges], unk_token="<unk>",
                               fuse_unk=True, byte_fallback=True, ignore_merges=True))
    tok.pre_tokenizer = pre
    tok.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
    configs["bpe-fallback"] = tok
    return configs


def cmd_tokenize(args):
    from tokenizers import Tokenizer

    out = os.path.join(ROOT, "testdata", "reference", "tokenize")
    for slug, m in MODELS.items():
        tok = Tokenizer.from_pretrained(m["repo"], revision=m["revision"])
        meta = {"model": m["repo"], "revision": m["revision"], "offset_unit": "codepoint", "versions": versions()}
        write_jsonl_gz(os.path.join(out, slug + ".jsonl.gz"), meta, tokenize_rows(tok))
        write_jsonl_gz(os.path.join(out, slug + ".pairs.jsonl.gz"), meta, pair_rows(tok))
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
        write_jsonl_gz(os.path.join(out, "tiny-" + name + ".pairs.jsonl.gz"), meta, pair_rows(tok))
        print("wrote tiny", name)
    extra = ["Hallo <unk> Welt", "<s>Hallo</s>", "a<unk>b", "  <unk>  ", "İstanbul ǅemal Ⅻ ﬁx",
             "It's   we'll\n\n they've 42x  ½ 😀\t", "Hallo <mask> Welt <|endoftext|>", "'re'S 'll ' d"]
    comp_dir = os.path.join(ROOT, "testdata", "reference", "tokenize", "components")
    for name, (cfg, tok) in component_configs().items():
        os.makedirs(comp_dir, exist_ok=True)
        with open(os.path.join(comp_dir, name + ".tokenizer.json"), "w", encoding="utf-8") as f:
            f.write(cfg)
        rows = tokenize_rows(tok)
        for i, text in enumerate(extra):
            enc = tok.encode(text)
            rows.append(enc_row(enc, id="extra-%d" % i, text=text, decoded=tok.decode(enc.ids)))
        enc = tok.encode("Wo trinkt Lea Kaffee?", "Im Café Krone.")
        rows.append(enc_row(enc, id="pair", text="Wo trinkt Lea Kaffee?", decoded=""))
        meta = {"model": "component-" + name, "offset_unit": "codepoint", "versions": versions()}
        write_jsonl_gz(os.path.join(comp_dir, name + ".jsonl.gz"), meta, rows)
        print("wrote component", name)


# --- loaders (TOK-002) and GPT-2 (TOK-014) ------------------------------------

GPT2 = {"repo": "openai-community/gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e"}


def tiny_spm_proto(charsmap):
    """A SentencePiece model in the XLM-R layout (<unk> <s> </s> first) with
    the pieces of the tiny Unigram tokenizer."""
    from sentencepiece import sentencepiece_model_pb2 as pb

    uni = json.load(open(os.path.join(ROOT, "testdata", "tinymodel", "unigram", "tokenizer.json"), encoding="utf-8"))
    m = pb.ModelProto()
    for piece, typ in (("<unk>", 2), ("<s>", 3), ("</s>", 3)):
        p = m.pieces.add()
        p.piece, p.score, p.type = piece, 0.0, typ
    for piece, score in uni["model"]["vocab"][4:]:
        if "\x00" in piece:
            continue  # SentencePiece stores pieces as C strings
        p = m.pieces.add()
        p.piece, p.score, p.type = piece, score, 1
    m.trainer_spec.model_type = 1
    m.trainer_spec.unk_id, m.trainer_spec.bos_id, m.trainer_spec.eos_id, m.trainer_spec.pad_id = 0, 1, 2, -1
    m.normalizer_spec.name = "nmt_nfkc"
    m.normalizer_spec.precompiled_charsmap = charsmap
    m.normalizer_spec.add_dummy_prefix = True
    m.normalizer_spec.remove_extra_whitespaces = True
    m.normalizer_spec.escape_whitespaces = True
    return m.SerializeToString()


def cmd_loaders(args):
    """References for tokenizers built from vocab.txt and
    sentencepiece.bpe.model (TOK-002) and for GPT-2's byte-level BPE."""
    from huggingface_hub import hf_hub_download
    from sentencepiece import sentencepiece_model_pb2 as pb
    from tokenizers import Tokenizer
    from transformers import BertTokenizerFast, XLMRobertaTokenizerFast

    out = os.path.join(ROOT, "testdata", "reference", "tokenize")
    tiny = os.path.join(ROOT, "testdata", "tinymodel")

    def write(slug, tok, pairs=True, model=None):
        meta = {"model": model or slug, "offset_unit": "codepoint", "versions": versions()}
        write_jsonl_gz(os.path.join(out, slug + ".jsonl.gz"), meta, tokenize_rows(tok))
        if pairs:
            write_jsonl_gz(os.path.join(out, slug + ".pairs.jsonl.gz"), meta, pair_rows(tok))
        print("wrote", slug)

    # vocab.txt of the tiny WordPiece tokenizer, cased via tokenizer_config.json.
    wp = json.load(open(os.path.join(tiny, "wordpiece", "tokenizer.json"), encoding="utf-8"))
    vocab = sorted(wp["model"]["vocab"].items(), key=lambda kv: kv[1])
    vdir = os.path.join(tiny, "vocab")
    os.makedirs(vdir, exist_ok=True)
    with open(os.path.join(vdir, "vocab.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(t + "\n" for t, _ in vocab))
    write_json(os.path.join(vdir, "tokenizer_config.json"), {"do_lower_case": False, "tokenizer_class": "BertTokenizer"})
    write("tiny-vocab", BertTokenizerFast.from_pretrained(vdir).backend_tokenizer)
    write("tiny-vocab-lower", BertTokenizerFast(vocab_file=os.path.join(vdir, "vocab.txt")).backend_tokenizer, pairs=False)

    # sentencepiece.bpe.model: the real one of multilingual-e5-small and a
    # tiny one with the same charsmap.
    e5 = MODELS["multilingual-e5-small"]
    spm = hf_hub_download(e5["repo"], "sentencepiece.bpe.model", revision=e5["revision"])
    write("multilingual-e5-small.spm", XLMRobertaTokenizerFast(vocab_file=spm).backend_tokenizer, model=e5["repo"])
    real = pb.ModelProto()
    real.ParseFromString(open(spm, "rb").read())
    sdir = os.path.join(tiny, "spm")
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, "sentencepiece.bpe.model"), "wb") as f:
        f.write(tiny_spm_proto(real.normalizer_spec.precompiled_charsmap))
    write("tiny-spm", XLMRobertaTokenizerFast(vocab_file=os.path.join(sdir, "sentencepiece.bpe.model")).backend_tokenizer)

    tok = Tokenizer.from_pretrained(GPT2["repo"], revision=GPT2["revision"])
    write("gpt2", tok, model=GPT2["repo"])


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


# --- nli (DeBERTa-v2, OFE-04) -----------------------------------------------

# The NLI model of OFE-04 (docs/10-offene-fragen.md); revision pinned (LP-4).
NLI_MODEL = {
    "slug": "mdeberta-v3-base-xnli",
    "repo": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "revision": "b5113eb38ab63efdd7f280f8c144ea8b13f978ce",
}
# German PAWS-X test split (paraphrase pairs; "may be freely used for any
# purpose", Google LLC). Exported once to JSONL from the Hugging Face dataset
# google-research-datasets/paws-x, config "de", split "test".
PAWSX = os.environ.get("PAWSX_DE_TEST", "/private/tmp/claude-501/nli/pawsx_de_test.parquet")


def read_pawsx():
    import pyarrow.parquet as pq

    rows = pq.read_table(PAWSX).to_pylist()
    return [{"id": int(r["id"]), "sentence1": r["sentence1"], "sentence2": r["sentence2"], "label": int(r["label"])}
            for r in rows]


def build_tiny_deberta(base, texts):
    """A tiny DebertaV2ForSequenceClassification with the tiny Unigram
    tokenizer (ENC-004, ENC-052). Few position buckets so that short inputs
    already exercise logarithmic bucketing."""
    import torch
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, PreTrainedTokenizerFast

    model_dir = os.path.join(base, "deberta")
    os.makedirs(model_dir, exist_ok=True)
    uni_path = os.path.join(base, "unigram", "tokenizer.json")
    tok = PreTrainedTokenizerFast(tokenizer_file=uni_path, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                  pad_token="<pad>", cls_token="<s>", sep_token="</s>")
    tok.model_max_length = 64
    tok.save_pretrained(model_dir)

    torch.manual_seed(44)
    config = DebertaV2Config(
        vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=48, max_position_embeddings=64, type_vocab_size=0, hidden_act="gelu",
        layer_norm_eps=1e-7, pad_token_id=1, relative_attention=True, position_buckets=8,
        max_relative_positions=-1, pos_att_type=["p2c", "c2p"], share_att_key=True,
        norm_rel_ebd="layer_norm", position_biased_input=False, pooler_hidden_size=32,
        pooler_hidden_act="gelu", pooler_dropout=0, num_labels=3,
        id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
        label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
    )
    model = DebertaV2ForSequenceClassification(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "LayerNorm.weight" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.3)
            p.copy_(p.half().float())  # stored as float16, computed in float32
    model.half().save_pretrained(model_dir, safe_serialization=True)
    model.float()

    cases = {}
    singles = corpus()[:6]
    pairs = [(f"pair-{i}", tr["query"], tr["similar"]) for i, tr in enumerate(read_jsonl(SIMILARITY)[:4])]
    for case_id, a, b in [(c, t, None) for c, t in singles] + pairs:
        enc = tok(a, b, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"], output_hidden_states=True)
        cases[case_id] = {
            "input_ids": enc["input_ids"][0].tolist(),
            "hidden_states": [h[0].tolist() for h in out.hidden_states],
            "logits": out.logits[0].tolist(),
        }
    write_json(os.path.join(model_dir, "reference", "deberta.json"),
               {"versions": versions(), "model": "tiny-deberta", "cases": cases})
    print("wrote", model_dir)


def cmd_nli(args):
    """References for the DeBERTa-v2 forward pass (ENC-004, ENC-050)."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position

    torch.set_num_threads(8)
    base = os.path.join(ROOT, "testdata", "tinymodel")
    build_tiny_deberta(base, training_texts())

    out_dir = os.path.join(ROOT, "testdata", "reference", "nli", NLI_MODEL["slug"])
    # Relative position buckets of the real configuration for |i-j| < 512.
    rel = build_relative_position(512, 1, bucket_size=256, max_position=512)[0, :, 0].tolist()
    rel_neg = build_relative_position(1, 512, bucket_size=256, max_position=512)[0, 0, :].tolist()
    write_json(os.path.join(out_dir, "buckets.json"), {
        "position_buckets": 256, "max_position": 512,
        "positive": rel, "negative": rel_neg,
        "layout": "positive[d] = bucket(d), negative[d] = bucket(-d), d = 0..511",
    })

    tok = AutoTokenizer.from_pretrained(NLI_MODEL["repo"], revision=NLI_MODEL["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        NLI_MODEL["repo"], revision=NLI_MODEL["revision"], torch_dtype=torch.float32).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    ent = labels.index("entailment")
    pairs = read_pawsx()
    rows, tp, fp, fn, correct = [], 0, 0, 0, 0
    for r in pairs:
        # One pair at a time, unpadded, as the Go encoder computes it.
        enc = tok(r["sentence1"], r["sentence2"], truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            logits = model(input_ids=enc["input_ids"]).logits[0].tolist()
        pred = int(np.argmax(logits))
        yes, gold = pred == ent, r["label"] == 1
        correct += yes == gold
        tp += yes and gold
        fp += yes and not gold
        fn += (not yes) and gold
        rows.append(dict(r, ids=enc["input_ids"][0].tolist(), logits=logits))
    # Hidden states of the shortest pair after the embeddings, the first and
    # the last layer, to locate errors (the full stack would be megabytes).
    short = min(range(len(rows)), key=lambda i: (len(rows[i]["ids"]), i))
    with torch.no_grad():
        out = model(input_ids=torch.tensor([rows[short]["ids"]]), output_hidden_states=True)
    layers = [0, 1, model.config.num_hidden_layers]
    hs = np.stack([out.hidden_states[l][0].numpy() for l in layers]).astype(np.float32)
    write_f32_gz(os.path.join(out_dir, "hidden.f32.gz"), hs)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    meta = {
        "model": NLI_MODEL["repo"], "revision": NLI_MODEL["revision"], "labels": labels,
        "dataset": "PAWS-X de test (google-research-datasets/paws-x)", "pairs": len(rows),
        "accuracy": round(correct / len(rows), 4), "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
        "paraphrase_rule": "predicted paraphrase = argmax(logits) is entailment",
        "hidden_pair": short, "hidden_layers": layers,
        "hidden_file": "hidden.f32.gz: pair hidden_pair, [len(hidden_layers)][tokens][hidden] float32 little-endian",
        "versions": versions(),
    }
    write_jsonl_gz(os.path.join(out_dir, "pawsx-de.jsonl.gz"), meta, rows)
    print("wrote", out_dir, json.dumps({k: meta[k] for k in ("accuracy", "precision", "recall", "f1")}))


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
    build_tiny_xlmr(base, texts)


def build_tiny_xlmr(base, texts):
    """A tiny XLMRobertaModel with the tiny Unigram tokenizer, CLS pooling and
    a Normalize module (ENC-002, ENC-021, ENC-022)."""
    import torch
    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel
    from sentence_transformers import SentenceTransformer, models

    model_dir = os.path.join(base, "xlmr")
    os.makedirs(model_dir, exist_ok=True)
    uni_path = os.path.join(base, "unigram", "tokenizer.json")
    tok = PreTrainedTokenizerFast(tokenizer_file=uni_path, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                  pad_token="<pad>", cls_token="<s>", sep_token="</s>")
    tok.model_max_length = 64
    tok.save_pretrained(model_dir)

    torch.manual_seed(43)
    config = XLMRobertaConfig(
        vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=48, max_position_embeddings=66, type_vocab_size=1, hidden_act="gelu_new",
        layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0, eos_token_id=2,
    )
    model = XLMRobertaModel(config, add_pooling_layer=False)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "LayerNorm.weight" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.1)
            p.copy_(p.bfloat16().float())  # exercise the BF16 path (ENC-010)
    model.bfloat16().save_pretrained(model_dir, safe_serialization=True)

    write_json(os.path.join(model_dir, "modules.json"), [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
    ])
    write_json(os.path.join(model_dir, "sentence_bert_config.json"), {"max_seq_length": 64, "do_lower_case": False})
    write_json(os.path.join(model_dir, "1_Pooling", "config.json"), {
        "word_embedding_dimension": 32,
        "pooling_mode_cls_token": True,
        "pooling_mode_mean_tokens": False,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    })
    os.makedirs(os.path.join(model_dir, "2_Normalize"), exist_ok=True)

    word = models.Transformer(model_dir, max_seq_length=64)
    pool = models.Pooling(32, pooling_mode="cls")
    st = SentenceTransformer(modules=[word, pool, models.Normalize()], device="cpu")
    st.eval()
    embed_reference(st, os.path.join(model_dir, "reference"), {"model": "tiny-xlmr"})
    print("wrote", model_dir)


def cmd_compat(args):
    """Derive the character classes that tokenizers takes from Rust crates
    (unicode_categories, the Rust standard library) by asking tokenizers
    itself about every code point, and write them as a Go table. This makes
    the Go tokenizer independent of the Unicode version of the Go release
    (ADR-004, ADR-011)."""
    from tokenizers import normalizers, pre_tokenizers

    clean = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=False, strip_accents=False, lowercase=False)
    strip = normalizers.StripAccents()
    lower = normalizers.Lowercase()
    bert_pre = pre_tokenizers.BertPreTokenizer()
    ws_split = pre_tokenizers.WhitespaceSplit()

    control, bert_ws, punct, rust_ws, mark = [], [], [], [], []
    lowercase = []
    for c in range(0x110000):
        if 0xD800 <= c <= 0xDFFF:
            continue
        ch = chr(c)
        n = clean.normalize_str(ch)
        if n == "":
            control.append(c)
        elif n == " " and ch != " ":
            bert_ws.append(c)
        if strip.normalize_str(ch) == "":
            mark.append(c)
        lo = lower.normalize_str(ch)
        if lo != ch:
            lowercase.append((c, lo))
        if len(ws_split.pre_tokenize_str("a" + ch + "a")) == 2:
            rust_ws.append(c)
        parts = bert_pre.pre_tokenize_str("a" + ch + "a")
        if len(parts) == 3 and parts[1][0] == ch:
            punct.append(c)

    def ranges(cps):
        out = []
        for c in cps:
            if out and out[-1][1] + 1 == c:
                out[-1][1] = c
            else:
                out.append([c, c])
        return out

    def table(name, doc, cps):
        lines = ["// %s %s" % (name, doc), "var %s = []runeRange{" % name]
        for lo, hi in ranges(cps):
            lines.append("\t{0x%04X, 0x%04X}," % (lo, hi))
        lines.append("}")
        return "\n".join(lines)

    v = versions()["tokenizers"]
    parts = [
        "// Code generated by scripts/reference/generate.py compat from tokenizers %s. DO NOT EDIT." % v,
        "",
        "package tokenize",
        "",
        "// compatVersion is the tokenizers version the tables were derived from.",
        'const compatVersion = "%s"' % v,
        "",
        table("bertControlTable", "lists the characters BertNormalizer(clean_text) removes.", control),
        "",
        table("bertWhitespaceTable", "lists the characters BertNormalizer(clean_text) turns into a space.", bert_ws),
        "",
        table("bertPunctTable", "lists the characters BertPreTokenizer isolates as punctuation.", punct),
        "",
        table("rustWhitespaceTable", "lists the characters of Rust's char::is_whitespace (WhitespaceSplit).", rust_ws),
        "",
        table("markTable", "lists the characters StripAccents removes.", mark),
        "",
        "// lowercaseTable maps characters to their Lowercase normalization.",
        "var lowercaseTable = []lowerMapping{",
    ]
    for c, lo in lowercase:
        parts.append('\t{0x%04X, "%s"},' % (c, "".join("\\U%08X" % ord(x) for x in lo)))
    parts.append("}")
    out = os.path.join(ROOT, "tokenize", "compat_tables.go")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
    print("wrote", out, "control", len(control), "punct", len(punct), "lower", len(lowercase))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tinymodel", help="create the tiny test model and its reference values")
    sub.add_parser("tokenize", help="tokenizer references for candidate and tiny tokenizers")
    sub.add_parser("loaders", help="references for vocab.txt, sentencepiece.bpe.model and GPT-2 (downloads)")
    sub.add_parser("embed", help="embedding references for candidate models")
    sub.add_parser("compat", help="character tables of tokenizers for package tokenize")
    sub.add_parser("nli", help="tiny DeBERTa-v2 model and mDeBERTa NLI references (needs the PAWS-X parquet)")
    args = p.parse_args()
    {"tinymodel": cmd_tinymodel, "tokenize": cmd_tokenize, "embed": cmd_embed, "compat": cmd_compat, "loaders": cmd_loaders, "nli": cmd_nli}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
