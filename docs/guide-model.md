# Guide: preparing a model

This guide covers the steps from a model on Hugging Face to a model package that `embed.Load`
reads (NFA-041). Only the first step uses the network. Everything after that runs offline (LP-7).

## 1. Choose a model

The default is `intfloat/multilingual-e5-small` (MIT license, 384 dimensions, 100 languages,
ADR-009). It is a good start for German text. Other models work if they meet all of these:

| Requirement | Supported |
| --- | --- |
| Architecture | BERT (`BertModel`), XLM-RoBERTa (`XLMRobertaModel`) or DeBERTa-v2/v3 (`DebertaV2Model`, ADR-019), as `config.json` declares it |
| Activation | `gelu`, `gelu_new`/`gelu_pytorch_tanh`, `relu` |
| Weights | `model.safetensors` in F32, F16, BF16 or F64 |
| Tokenizer | `tokenizer.json`, or `sentencepiece.bpe.model` (XLM-R), or `vocab.txt` (BERT) |
| Tokenizer models | WordPiece, Unigram, BPE (byte-level like GPT-2/RoBERTa, or with byte fallback) |
| Pooling | mean, CLS, max, mean with √length, from `1_Pooling/config.json` |

A model that uses something else fails to load with an error that names the missing part
(TOK-001, ENC-011). Nothing is guessed silently.

Check the model license before you ship it. The library does not distribute models.

## 2. Fetch the package

```bash
gopher-embed fetch                                   # default model, pinned revision
gopher-embed fetch -revision 614241f… intfloat/multilingual-e5-small
gopher-embed fetch -out models/minilm sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

`fetch` does the following:

1. Resolves the revision to a commit.
2. Downloads `config.json`, `model.safetensors`, the first tokenizer file that exists
   (`tokenizer.json`, otherwise `sentencepiece.bpe.model`, otherwise `vocab.txt` together with
   `tokenizer_config.json`) and the sentence-transformers files (`modules.json`,
   `sentence_bert_config.json`, `1_Pooling/config.json`).
3. Writes `manifest.json`.

The manifest records:

- the model ID `repo@commit/quantization`
- dimension, maximum length, pooling and normalization
- the role prefixes
- the license
- a SHA-256 checksum for every file

`embed.Load` checks all of this (API-012). A package whose files were changed afterwards no longer
loads.

### Role prefixes

e5 models expect `query: ` before search queries and `passage: ` before documents. `fetch` knows
these prefixes for the e5 family and writes them into the manifest. For other models, pass them
yourself:

```bash
gopher-embed fetch -prefix query="Represent this sentence for searching: " acme/model
```

Callers only choose the role (`embed.Query`, `embed.Passage` or a custom role) and never write the
prefix themselves (ENC-030).

### Files you already have

If the files are already on disk (copied from elsewhere, or from another tool's cache), write the
manifest with:

```bash
gopher-embed manifest -repo intfloat/multilingual-e5-small -revision 614241f… -license mit models/e5
```

## 3. Quantize (optional, recommended)

```bash
gopher-embed quantize models/multilingual-e5-small models/multilingual-e5-small-int8
```

This stores the linear layers and the word embedding table as int8, with one scale per output
channel, and keeps the arithmetic in float32 (ADR-013). Memory drops from 471 MB to 137 MB.

The command prints a quality report on the built-in German text set: cosine to float32 (mean and
minimum) and the change in Recall@10 (ENC-042, ENC-043). If the limits are missed, it still writes
the files so you can inspect them, but exits with an error, and the result should not be used. For e5
the report shows:

| Measure | Result |
| --- | --- |
| Mean cosine | 0.99987 |
| Minimum cosine | 0.99906 |
| Recall@10 loss | 1.3 percentage points |

The result is `model.gemb`, a single checksummed file (ENC-012). It is loaded instead of
`model.safetensors`. On macOS, Linux and the BSDs the file is memory-mapped (ENC-013), so loading
e5 int8 takes about 30 ms and the weights stay in the page cache instead of the Go heap. On other
systems the file is read. `encoder.WithoutMemoryMap()` forces reading.

## 4. Check the package

```bash
echo "Lea trinkt Kaffee im Café Krone." | gopher-embed embed models/multilingual-e5-small-int8
gopher-embed bench models/multilingual-e5-small-int8
```

`bench` measures latency of a short sentence on one core and on all cores, and throughput. Compare
the numbers with [`performance.md`](performance.md).

## 5. Use it

```go
m, err := embed.Load("models/multilingual-e5-small-int8")
v, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
```

Vectors from different models (or the same model in float32 and int8) must not be mixed in one
index. The index stores the model ID and refuses vectors from another model (LP-5). After a model
change, rebuild the index from the texts with `index.Rebuild` (LP-3).

## Classification models (NLI)

The encoder also runs sequence classification checkpoints of the DeBERTa-v2 architecture
(DeBERTa-v3 models). The NLI model of OFE-04 is
`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (MIT license, 279 M parameters,
labels entailment, neutral, contradiction). Fetch it like an embedding model:

```bash
gopher-embed fetch -revision b5113eb38ab63efdd7f280f8c144ea8b13f978ce -out models/mdeberta-nli \
    MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
```

If the files are already in the Hugging Face cache, write a manifest for a copy instead
(`gopher-embed manifest`, see above). Package `nli` classifies pairs of a premise and a
hypothesis (RNK-010):

```go
m, err := nli.Load("models/mdeberta-nli")
res, err := m.Classify(ctx, "Lea trinkt Kaffee im Café Krone.", "Lea ist im Café.")
fmt.Println(res.Label, res.Probs) // the most likely label, and one probability per label
```

`ClassifyBatch` takes several pairs. For other classification models, `encoder.Model.Classify`
returns the raw logits in the order of `Labels()`.

Pairs are not padded, so a pair gets the same logits alone and in a batch. Only the DeBERTa-v3
variant is supported: relative attention with log buckets, c2p and p2c with shared keys, no
absolute positions. Other DeBERTa options fail with an error that names them. Rerankers (XLM-R
with one output) have their own package, see [guide-rerank.md](guide-rerank.md).

## Tokenizer files

`tokenize.LoadDir` (used by `embed.Load`) looks for the tokenizer files in this order:

| File | Produces |
| --- | --- |
| `tokenizer.json` | Exactly the Hugging Face tokenizer it describes. |
| `sentencepiece.bpe.model` | The tokenizer that `XLMRobertaTokenizerFast` builds from it: Unigram with the fairseq IDs, the precompiled charsmap, trailing white space stripped, `<s> A </s>`. |
| `vocab.txt` | The tokenizer that `BertTokenizerFast` builds from it: BertNormalizer, WordPiece with `##`, `[CLS] A [SEP]`. Options come from `tokenizer_config.json` (`do_lower_case`, `strip_accents`, `tokenize_chinese_chars`, special tokens); without that file the BERT defaults apply (lowercase). |

All three are checked against the Python reference token by token (TOK-002, TOK-030). Prefer
`tokenizer.json` when a model ships one. For example, the `tokenizer.json` of XLM-R models was
produced by an older converter and keeps trailing white space as a token, while a tokenizer built
from `sentencepiece.bpe.model` today drops it. Both behave exactly like their Python counterparts.

## Troubleshooting

| Error | Cause |
| --- | --- |
| `tokenize: unsupported: …` | The tokenizer uses a component that is not implemented. The message names it. |
| `encoder: unsupported architecture` | Not BERT, XLM-RoBERTa or DeBERTa-v3, or an unsupported activation or DeBERTa option. |
| `encoder: model has no classification head` | `Classify` on an embedding model. |
| `missing or invalid tensors [...]` | The weights do not match `config.json`. The names are listed. |
| `checksum mismatch` | A package file was changed after `fetch`/`manifest`. Fetch again or write a new manifest. |
| `model.gemb was made for another config.json` | `model.gemb` and `config.json` come from different models. |
