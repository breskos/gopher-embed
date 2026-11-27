# 10 – Offene Fragen

Diese Punkte sind nicht entschieden. Nicht stillschweigend festlegen: nachfragen oder konfigurierbar bauen.

| ID | Frage | Optionen / Stand |
|---|---|---|
| OFE-01 | Standardmodell | **Entschieden [E] 2026-11-27: `intfloat/multilingual-e5-small`** (Rollen query/passage, 512 Tokens, MIT-Lizenz, kommerziell nutzbar; ADR-009) |
| OFE-02 | Name des Repositorys | Arbeitsname `gopher-embed` |
| OFE-03 | Go-Assembler für Kerne | **Entschieden [E] 2026-11-27: reines Go, kein Assembler.** Zielsystem ist ein Mac Studio oder Mac mini (Apple Silicon, viele Kerne); der Geschwindigkeitsgewinn rechtfertigt den Wartungsaufwand nicht (ADR-008). |
| OFE-04 | NLI-Modell | Mehrsprachiges Modell mit XLM-R-Architektur finden oder DeBERTa-v3 zusätzlich unterstützen |
| OFE-05 | Indexformat | **Entschieden [E] 2026-11-27: Verzeichnis mit einer Datei pro Namespace (pro Figur) als Standard.** Eine Datei pro Index bleibt wählbar (ADR-014). |
| OFE-06 | Embedding-Dimension kürzen | Matryoshka-Kürzung für Modelle, die es unterstützen (kleinerer Index) |
| OFE-07 | Gemeinsames Repo mit gopher-learn | eigenständig (Stand) oder später ein gemeinsames Dach-Repo |
| OFE-08 | Weitere Sprachen für Satzzerlegung und Muster | **Entschieden [E] 2026-11-27: Deutsch und Englisch.** Die Sprachregeln liegen als austauschbare Tabelle vor, weitere Sprachen lassen sich später ergänzen. |
