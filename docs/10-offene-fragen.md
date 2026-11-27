# 10 – Offene Fragen

Diese Punkte sind nicht entschieden. Nicht stillschweigend festlegen: nachfragen oder konfigurierbar bauen.

| ID | Frage | Optionen / Stand |
|---|---|---|
| OFE-01 | Standardmodell | `multilingual-e5-small` / `paraphrase-multilingual-MiniLM-L12-v2` / `bge-m3`; Entscheidung nach Vergleich auf deutschen Testsätzen (ENC-053) |
| OFE-02 | Name des Repositorys | Arbeitsname `gopher-embed` |
| OFE-03 | Go-Assembler für Kerne | erlaubt hinter reiner Go-Variante (NFA-004) oder strikt nur Go |
| OFE-04 | NLI-Modell | **Entschieden [E] 2026-11-28: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`** (DeBERTa-v2-Architektur, 279 M Parameter). Begründung: auf dem unabhängigen Test PAWS-X (de, 2.000 Paare) F1 0,75 gegenüber 0,64 für `joeddav/xlm-roberta-large-xnli`; das XLM-R-Modell hatte auf XNLI 99,4 % erreicht, weil es die Testpaare aus dem Training kannte. Einschränkung: PAWS-X prüft Paraphrasen, nicht dreiklassige NLI; ein zweites unabhängiges Set steht aus. |
| OFE-05 | Indexformat | eine Datei pro Index oder ein Verzeichnis mit einer Datei pro Namespace als Standard |
| OFE-06 | Embedding-Dimension kürzen | Matryoshka-Kürzung für Modelle, die es unterstützen (kleinerer Index) |
| OFE-07 | Gemeinsames Repo mit gopher-learn | eigenständig (Stand) oder später ein gemeinsames Dach-Repo |
| OFE-08 | Weitere Sprachen für Satzzerlegung und Muster | nur Deutsch und Englisch oder mehr |
