# gopher-embed – Anweisungen für den Coding-Agenten

gopher-embed ist eine Bibliothek in purem Go für Text-Embeddings und Textwerkzeuge: Tokenizer,
Encoder-Inferenz, Vektorindex, Auswahl unter Token-Budget, Namenserkennung und extraktive
Zusammenfassung. Sie läuft vollständig im Prozess, ohne cgo, ohne GPU, ohne externe Dienste.

Sie ist die Schwesterbibliothek von [gopher-learn](https://github.com/breskos/gopher-learn):
gopher-embed macht aus Text Vektoren und findet Ähnliches, gopher-learn trainiert darauf Klassifikatoren
und Regressoren. Erster Abnehmer ist die Lebenssimulation urbs42.

Diese Dateien sind das Ergebnis des Requirements Engineering. Baue die Bibliothek auf ihrer Grundlage.

## Lesereihenfolge

1. `docs/00-vision.md` – Ziel, Abgrenzung, Leitprinzipien, Glossar
2. `docs/01-tokenize.md` – Tokenizer
3. `docs/02-encoder.md` – Embedding-Inferenz
4. `docs/03-index.md` – Vektorindex
5. `docs/04-select.md` – Bewertung, Auswahl, Budget, semantischer Cache
6. `docs/05-match.md` – Namens- und Mustererkennung
7. `docs/06-summarize.md` – Satzzerlegung, Gruppierung, extraktive Zusammenfassung
8. `docs/07-rerank-nli.md` – Cross-Encoder und Folgerungsmodell (Ausbau)
9. `docs/08-api-und-integration.md` – öffentliche API, CLI, Modellverwaltung, Einbindung in urbs42
10. `docs/09-nichtfunktional.md` – Leistung, Robustheit, Tests, Lizenz
11. `docs/10-offene-fragen.md` – noch nicht entschiedene Punkte
12. `docs/11-roadmap.md` – Meilensteine
13. `docs/12-execution-plan.md` – Umsetzungsplan: Befunde, Entscheidungsbedarf, Arbeitspakete je Meilenstein

## Kennzeichnung der Anforderungen

- Jede Anforderung hat eine ID (z. B. `ENC-012`). Verweise in Code-Kommentaren, Commits und Tests darauf.
- Priorität: **MUSS** (Kern), **SOLL** (wichtig, aber verschiebbar), **KANN** (Ausbau).
- **[E]** = vom Auftraggeber ausdrücklich entschieden. Nicht ohne Rückfrage ändern.
- **[V]** = Vorschlag aus der Anforderungsanalyse. Darf mit Begründung angepasst werden.

## Arbeitsweise

- Arbeite inkrementell entlang `docs/11-roadmap.md`. Jeder Meilenstein ist lauffähig, getestet und dokumentiert.
- Entscheide Punkte aus `docs/10-offene-fragen.md` nicht stillschweigend. Frag nach oder mache sie konfigurierbar.
- Halte Architekturentscheidungen kurz in `docs/adr/NNN-titel.md` fest (Kontext, Entscheidung, Folgen).
- Korrektheit wird gegen Referenzimplementierungen gemessen (Hugging Face `tokenizers`,
  `sentence-transformers`). Referenzwerte werden einmalig in Python erzeugt und als Testdaten eingecheckt;
  zur Laufzeit und in der CI läuft kein Python.
- Wenn eine Anforderung technisch nicht sinnvoll umsetzbar ist, sag das und schlage eine Alternative vor.
- Dokumentation, Code und Bezeichner auf Englisch (wie gopher-learn). Diese Anforderungsdokumente sind Deutsch.
- Deutsch ist die wichtigste Zielsprache für Tests und Beispiele.

## Leitprinzipien (Kurzfassung, Details in 00-vision.md)

1. Pures Go, keine Abhängigkeiten außerhalb der Standardbibliothek, kein cgo.
2. Ergebnisse sind reproduzierbar: gleiche Eingabe, gleiches Modell, gleiche Ausgabe.
3. Abgeleitete Daten (Vektoren, Indizes) sind jederzeit aus den Quelltexten neu berechenbar.
4. Jedes Paket ist einzeln nutzbar.
5. Keine Netzwerkzugriffe zur Laufzeit der Bibliothek.
