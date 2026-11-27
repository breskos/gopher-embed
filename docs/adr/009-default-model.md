# ADR-009: Default model multilingual-e5-small

Status: accepted (2026-11-27, client decision for OFE-01)

## Context

ENC-060 names two candidates, `intfloat/multilingual-e5-small` and
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; OFE-01 asks
which becomes the default. Both are BERT models with 12 layers and 384
dimensions and the XLM-R tokenizer (ADR-003).

| | multilingual-e5-small | paraphrase-multilingual-MiniLM-L12-v2 |
|---|---|---|
| German triples (ENC-053) | 16/16 | 16/16 |
| Agreement with sentence-transformers | max \|Δ\| 2.5e-7 | 6.3e-7 |
| int8 quality (ENC-042) | cos 0.99987, recall loss 1.3 pp | 0.99988, 0.75 pp |
| Roles | query / passage prefixes (asymmetric search) | none (symmetric) |
| Maximum length | 512 tokens | 128 tokens |
| Normalized output | yes | no |
| License | MIT | Apache-2.0 |

## Decision

The default model is **intfloat/multilingual-e5-small** at revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`. `embed.DefaultModel` names it,
and `gopher-embed fetch` without arguments downloads it.

Reasons: urbs42 mostly searches long memories with short questions, which
is what the query/passage roles are for; texts up to 512 tokens; normalized
vectors (dot product = cosine). The MIT license permits commercial use; when
the model files are distributed, the copyright notice and license text must
be included.

## Consequences

- Similarity values of e5 lie in a narrow band: on the German triples the
  similar sentence beat the dissimilar one by 0.055 on average, against
  0.40 for paraphrase-MiniLM (ADR-003). Thresholds for the semantic cache, near-duplicates and
  grouping (SEL-011, SEL-030, SUM-010) must be calibrated for this model and
  are model-specific; they belong to configuration, not constants.
- paraphrase-MiniLM stays supported and tested as the second model.
