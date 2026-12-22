#!/usr/bin/env bash
# Downloads the model files needed by reference tests into the Hugging Face
# cache layout (models--org--name/snapshots/<revision>/<file>).
# Revisions are pinned; keep them in sync with internal/testcorpus and
# scripts/reference/generate.py. Changing this file invalidates the CI cache.
set -euo pipefail
root=${1:?cache directory}
fetch() {
  local repo=$1 rev=$2 file=$3
  local dir="$root/models--${repo//\//--}/snapshots/$rev"
  [[ -s "$dir/$file" ]] && return
  mkdir -p "$(dirname "$dir/$file")"
  curl -sfSL --retry 3 -o "$dir/$file.tmp" "https://huggingface.co/$repo/resolve/$rev/$file"
  mv "$dir/$file.tmp" "$dir/$file"
  echo "fetched $repo@$rev/$file"
}
files="tokenizer.json config.json model.safetensors modules.json sentence_bert_config.json 1_Pooling/config.json"
for f in $files; do
  fetch intfloat/multilingual-e5-small 614241f622f53c4eeff9890bdc4f31cfecc418b3 "$f"
  fetch sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 e8f8c211226b894fcb81acc59f3b34ba3efd5f42 "$f"
done
# TOK-002 and TOK-014: SentencePiece loader and byte-level BPE.
fetch intfloat/multilingual-e5-small 614241f622f53c4eeff9890bdc4f31cfecc418b3 sentencepiece.bpe.model
fetch openai-community/gpt2 607a30d783dfa663caf39e06633721c8d4cfcd7e tokenizer.json
# ENC-004, OFE-04: the DeBERTa-v2 NLI model (MIT license, 557 MB float16).
for f in config.json tokenizer.json model.safetensors; do
  fetch MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 b5113eb38ab63efdd7f280f8c144ea8b13f978ce "$f"
done
# RNK-001, ADR-021: the two rerankers (Apache-2.0, 2.3 GB and 0.5 GB). Keep in
# sync with package rerank.
for f in config.json tokenizer.json model.safetensors; do
  fetch BAAI/bge-reranker-v2-m3 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e "$f"
  fetch cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 1427fd652930e4ba29e8149678df786c240d8825 "$f"
done
