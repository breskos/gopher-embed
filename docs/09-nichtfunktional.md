# 09 – Nichtfunktionale Anforderungen

## Technik

**NFA-001 MUSS [E]** Go, keine Abhängigkeiten außerhalb der Standardbibliothek, kein cgo (LP-1).

**NFA-002 MUSS [V]** Mindestversion Go 1.24 (wie gopher-learn).

**NFA-003 MUSS [V]** Läuft auf linux/amd64, linux/arm64, darwin/arm64, windows/amd64. CI baut zusätzlich
für 32-Bit, damit keine Annahmen über Wortbreiten entstehen.

**NFA-004 SOLL [V]** Optimierte Kerne für amd64 und arm64 dürfen Go-Assembler nutzen, nur hinter einer
reinen Go-Variante mit identischem Ergebnis innerhalb der Toleranz und mit Build-Tag zum Abschalten.

## Leistung (Ziele, im jeweiligen Meilenstein messen und festschreiben)

**NFA-010 SOLL [V]** Ein Satz (≤ 64 Tokens) mit einem 384-dimensionalen Small-Modell in int8:
unter 20 ms auf einem Kern eines Apple M1.
*Festgeschrieben in v0.4 (reines Go, OFE-03):* kurzer Satz ≤ 50 ms auf einem Kern, ≤ 20 ms auf allen Kernen
eines M1; gemessen 45,8 / 18,0 ms (`docs/performance.md`).

**NFA-011 SOLL [V]** Durchsatz mit allen Kernen: mindestens 200 kurze Sätze pro Sekunde auf einem Apple M1.
*Festgeschrieben in v0.4:* ≥ 100 Sätze/s auf einem M1 mit 8 Kernen; gemessen 110 (int8) bzw. 122 (float32).

**NFA-012 SOLL [V]** Speicher: Small-Modell in int8 unter 200 MB im Arbeitsspeicher.

**NFA-013 MUSS [V]** Wiederverwendete Kodierer und Suchen allokieren im eingeschwungenen Zustand nicht
oder nur konstant viel.
*Umgesetzt in v0.6.1 (ADR-016):* Encoder und Indexsuche allokieren im eingeschwungenen Zustand nur
ihr Ergebnis und einen konstanten Anteil (Tests `TestEmbedSteadyStateAllocations`,
`TestSearchAllocationsIndependentOfSize`). Der Tokenizer allokiert proportional zu seiner Ausgabe.

**NFA-014 MUSS [V]** Benchmarks für Tokenizer, Encoder, Index, Auswahl und Namenserkennung; jede
Pull-Anfrage wird gegen den Hauptzweig gemessen und scheitert bei Rückschritten über einer Schwelle.

## Robustheit

**NFA-020 MUSS [V]** Keine Panik bei fehlerhaften Eingaben oder Dateien; Fehler werden zurückgegeben.

**NFA-021 MUSS [V]** Fuzz-Tests für alle Lader und Parser (tokenizer.json, safetensors, Modellformat,
Indexformat, Muster).

**NFA-022 MUSS [V]** Wettlauftests (`go test -race`) für alle nebenläufigen Teile in der CI.

## Tests und Qualität

**NFA-030 MUSS [V]** Testabdeckung der Kernpakete mindestens 85 %.

**NFA-031 MUSS [V]** Referenztests (TOK-030, ENC-050) laufen in der CI; große Modelldateien werden
zwischengespeichert, nicht eingecheckt.

**NFA-032 MUSS [V]** Ausführbare Beispiele (`Example…`) für jedes Paket auf pkg.go.dev.

**NFA-033 MUSS [V]** `go vet`, `staticcheck` und `gofmt` ohne Befund.

## Dokumentation und Veröffentlichung

**NFA-040 MUSS [V]** README auf Englisch mit Schnellstart, Paketübersicht, Leistungstabelle und Grenzen.

**NFA-041 MUSS [V]** Leitfäden: Modell vorbereiten, Index verwenden, Abruf für LLM-Prompts, Zusammenspiel
mit gopher-learn.

**NFA-042 MUSS [V]** Semantische Versionierung; bis v1.0.0 dürfen Nebenversionen die API brechen, mit
Hinweisen im CHANGELOG.

**NFA-043 MUSS [V]** Versionierte Dateiformate; ältere Formate bleiben lesbar oder es gibt ein Umwandlungswerkzeug.

**NFA-044 SOLL [V]** Lizenz Apache-2.0 (wie gopher-learn). Lizenzen der Modelle werden im Manifest
geführt und in der Dokumentation genannt; Modelle werden nicht mit der Bibliothek verteilt.
