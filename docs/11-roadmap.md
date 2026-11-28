# 11 – Roadmap (Vorschlag) [V]

Jeder Meilenstein ist lauffähig, getestet, dokumentiert und als Version veröffentlicht.

**v0.1 – Fundament.** Modulgerüst, CI (Tests, Race, Fuzz, Benchmarks, Lint), Paket `vec`, Skript für
Referenzwerte, Testkorpus Deutsch.

**v0.2 – Tokenizer.** `tokenize` mit WordPiece und Unigram, Laden aus `tokenizer.json`, exakte
Übereinstimmung mit der Referenz für die Kandidatenmodelle (TOK-030).

**v0.3 – Encoder float32.** BERT und XLM-R, safetensors, Pooling, Normierung, Rollen und Präfixe,
Referenzübereinstimmung (ENC-050), Gesamt-API `embed`, Modellpaket mit Manifest, CLI `fetch` und `embed`.
Ab hier ist urbs42 nutzbar (Gedächtnisabruf).

**v0.4 – Schnell.** int8-Quantisierung (ENC-040–043), optimierte Kerne, Parallelisierung, CLI `quantize`
und `bench`, Leistungsziele festschreiben. Entscheidung Standardmodell (OFE-01).

**v0.5 – Index.** Exakte Suche, Namespaces, Metadatenfilter, int8-Speicher, atomare Persistenz,
Neuaufbau, CLI `search` und `inspect`.

**v0.6 – Auswahl.** `pick` (vormals `select`, ADR-001) mit Bewertung, MMR, Duplikaten, Budget-Töpfen und semantischem Cache.

**v0.7 – Namen und Muster.** `match` mit Gazetteer, deutscher Normalisierung, Beugung, Mustern;
unscharfe Suche.

**v0.8 – Verdichten.** `summarize` mit Satzzerlegung, Gruppierung, TextRank. Beispiele mit gopher-learn.

**v0.9 – Groß.** HNSW mit Qualitätsgrenze (IDX-021/022), Memory-Mapping, Verdichtung des Index.

**v0.10 – Genauer.** `rerank` und `nli` (OFE-04 entschieden: mDeBERTa-v3). Stand 2026-11-28: DeBERTa-v2-Vorwärtsrechnung
mit Klassifikationskopf erledigt (ADR-019); `rerank` und die `nli`-API folgen.

**v1.0 – Stabile API.**
