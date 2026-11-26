# 00 – Vision, Abgrenzung, Leitprinzipien, Glossar

## Vision

Text verstehen, ohne ein generatives Sprachmodell zu fragen. gopher-embed macht aus Sätzen Vektoren,
findet Ähnliches in Millisekunden, erkennt bekannte Namen und fasst Texte extraktiv zusammen. Alles
läuft im eigenen Go-Prozess, auf gewöhnlichen CPUs, ohne Server, GPU oder Internet.

Damit sparen Anwendungen LLM-Aufrufe, machen ihre Prompts kleiner und relevanter und bleiben
funktionsfähig, wenn kein LLM erreichbar ist.

## Ziele

- Embeddings in purem Go, deren Werte nachweisbar mit der Referenz (`sentence-transformers`) übereinstimmen.
- Gute Qualität für Deutsch, durch mehrsprachige Modelle auch für andere Sprachen.
- Ein Vektorindex mit getrennten Bereichen (Namespaces), Metadatenfiltern und atomarer Persistenz.
- Werkzeuge rund um Abruf: Bewertung nach Relevanz, Aktualität und Wichtigkeit, vielfältige Auswahl,
  Auswahl unter Token-Budget, semantischer Cache.
- Leichte Textwerkzeuge ohne neuronales Netz: Namenserkennung, Muster, Satzzerlegung.
- Nahtloses Zusammenspiel mit gopher-learn (Vektoren als Eingabe für Klassifikatoren und k-means).

## Nicht-Ziele

- **Keine Textgenerierung.** Kein Decoder, kein Chat, keine LLM-Inferenz. [E]
- **Kein Training von Encodern.** Modelle werden geladen, nicht trainiert oder feinjustiert.
  Klassifikatoren auf Embeddings trainiert gopher-learn.
- Keine GPU-Unterstützung, kein BLAS, kein ONNX-Laufzeit-Binding.
- Kein verteilter Index und keine Datenbank. Der Index lebt im Prozess und in einer Datei.

## Leitprinzipien

**LP-1 Pures Go.** [E] Keine Abhängigkeiten außerhalb der Standardbibliothek, kein cgo. Wie gopher-learn.

**LP-2 Eigenes Repository, importierbar.** [E] gopher-embed ist ein eigenständiges Go-Modul, das urbs42
und andere Projekte importieren.

**LP-3 Nachweisbar korrekt.** [V] Tokenizer und Encoder werden gegen eingecheckte Referenzwerte getestet.
Abweichungen über einer Toleranz lassen die CI scheitern.

**LP-4 Reproduzierbar.** [V] Gleiche Eingabe, gleiches Modell, gleiche Konfiguration → bit-identisches
Ergebnis, unabhängig von der Anzahl der CPU-Kerne. Zufall (z. B. im HNSW-Graph) nur mit Seed.

**LP-5 Abgeleitete Daten.** [V] Vektoren und Indizes tragen die Kennung des Modells, das sie erzeugt hat.
Sie sind aus den Quelltexten neu berechenbar und werden bei Modellwechsel nicht stillschweigend gemischt.

**LP-6 Pakete einzeln nutzbar.** [V] Wer nur den Index oder nur die Namenserkennung braucht, muss
kein Modell laden.

**LP-7 Kein Netzwerk zur Laufzeit.** [V] Die Bibliothek lädt Modelle nur aus lokalen Dateien. Ein
Herunterladen ist ausschließlich Aufgabe des CLI-Werkzeugs und nur auf ausdrücklichen Aufruf.

**LP-8 Klein und schnell genug für Dienste.** [V] Speicherbedarf und Latenz sind gemessen, dokumentiert
und in der CI gegen Rückschritte abgesichert.

## Paketübersicht

| Paket | Zweck | Präfix der IDs |
|---|---|---|
| `tokenize` | Text → Token-IDs | TOK |
| `encoder` | Token-IDs → Embedding | ENC |
| `vec` | Vektor-Hilfsfunktionen | ENC (Abschnitt vec) |
| `index` | Speichern und Suchen von Vektoren | IDX |
| `select` | Bewerten, vielfältig auswählen, Budget, Cache | SEL |
| `match` | Namen, Begriffe und Muster im Text finden | MAT |
| `summarize` | Sätze, Gruppen, extraktive Zusammenfassung | SUM |
| `rerank`, `nli` | Cross-Encoder, Folgerung/Widerspruch | RNK |
| `embed` | Bequeme Gesamt-API, Modellverwaltung | API |
| `cmd/gopher-embed` | Kommandozeilenwerkzeug | API |

## Glossar

| Begriff | Bedeutung |
|---|---|
| Embedding | Vektor fester Länge, der die Bedeutung eines Textes abbildet |
| Encoder | Transformer-Modell, das Text in Embeddings übersetzt (BERT, XLM-R) |
| Pooling | Zusammenfassen der Token-Vektoren zu einem Satzvektor (Mittelwert, CLS) |
| Rolle | Ob ein Text als Suchanfrage (`query`) oder als Dokument (`passage`) eingebettet wird |
| Namespace | Abgegrenzter Bereich im Index (in urbs42: eine Figur) |
| HNSW | Hierarchical Navigable Small World, Graph für schnelle Näherungssuche |
| MMR | Maximal Marginal Relevance, Auswahl relevanter und zugleich verschiedener Treffer |
| Gazetteer | Verzeichnis bekannter Namen mit Varianten |
| Referenzwerte | Mit Python erzeugte Soll-Ergebnisse, gegen die getestet wird |
| Modellpaket | Verzeichnis mit Gewichten, Tokenizer, Konfiguration und Manifest |
