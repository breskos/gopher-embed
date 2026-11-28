// Package nli classifies a premise and a hypothesis as entailment, neutral or
// contradiction with a sequence classification model such as
// MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (RNK-010 ff.,
// OFE-04, ADR-019).
//
// A pair is tokenized as "[CLS] premise [SEP] hypothesis [SEP]" and
// truncated to the model's maximum length, then run through the
// classification head of package encoder. The result holds one probability
// per label (RNK-012). The probabilities of one pair are the same alone and
// in any batch.
//
// The model is loaded from a directory with config.json, model.safetensors
// (or model.gemb), and tokenizer.json. The labels come from id2label of
// config.json, so models with other label names work as well.
package nli
