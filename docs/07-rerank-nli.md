# 07 – Cross-encoder and entailment model (`rerank`, `nli`)

Extension stage. Both models score a text pair jointly instead of comparing two separate vectors.
That is more accurate but slower, so it is only used for the best candidates.

## Reranking

**RNK-001 MAY [V]** Cross-encoder based on the encoder architectures (ENC-001/002) with a
classification head; input is a sentence pair (TOK-022), output a relevance score.

**RNK-002 MAY [V]** Re-scoring of a result list from the index; only the first n are re-scored.

**RNK-003 MAY [V]** Reference tests against sentence-transformers `CrossEncoder`, as in ENC-050.

## Entailment / contradiction (NLI)

**RNK-010 MAY [V]** Model for the classes entailment, contradiction and neutral for a pair (premise, hypothesis).

**RNK-011 MAY [V]** Use case: check whether a claim contradicts a known fact (in urbs42: the fact guardian
against the world bible).

**RNK-012 MAY [V]** Output as probabilities of the three classes.

**RNK-013 MAY [V]** A multilingual model with a supported architecture is searched for and documented.
Many good NLI models use DeBERTa; that would require one more architecture (see OFE-04).

## Classification heads

**RNK-020 MUST [V]** Own classifiers on embeddings (e.g. tone, kind of utterance, importance) are not built
inside gopher-embed but trained with gopher-learn. gopher-embed provides a working example
(`examples/classify`) from text through embedding to the learned class.
