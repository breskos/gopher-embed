# 08 – API, CLI, Modellverwaltung, Einbindung

## Gesamt-API (`embed`)

**API-001 MUSS [V]** Ein Einstiegspunkt, der ein Modellpaket lädt und Tokenizer, Encoder und Präfixe
zusammenführt:

```go
m, err := embed.Load("models/multilingual-e5-small-int8")
vecs, err := m.Embed(ctx, []string{"Lea trinkt Kaffee im Café Krone."}, embed.Passage)
q, err := m.EmbedOne(ctx, "Wo trinkt Lea Kaffee?", embed.Query)
```

**API-002 MUSS [V]** Schnittstelle für Abnehmer, damit sie ohne Abhängigkeit von Interna austauschbar ist
(in urbs42 stehen dahinter auch Ollama oder andere Anbieter):

```go
type Embedder interface {
    Embed(ctx context.Context, texts []string, role Role) ([][]float32, error)
    Dim() int
    ModelID() string   // z. B. "intfloat/multilingual-e5-small@<revision>/int8"
    MaxTokens() int
}
```

**API-003 MUSS [V]** Fehler sind typisiert und mit `errors.Is` prüfbar (z. B. `ErrUnsupportedArchitecture`,
`ErrModelMismatch`, `ErrCorruptFile`, `ErrDimensionMismatch`).

**API-004 MUSS [V]** Keine globalen Zustände; mehrere Modelle gleichzeitig ladbar.

**API-005 MUSS [V]** Optionale Protokollierung über `log/slog`, standardmäßig still.

## Modellpaket

**API-010 MUSS [V]** Ein Modellpaket ist ein Verzeichnis mit: Gewichten (safetensors oder ENC-012),
`config.json`, `tokenizer.json`, Pooling-Konfiguration und einem `manifest.json`.

**API-011 MUSS [V]** Das Manifest enthält: Modellkennung mit Revision, Architektur, Dimension, maximale
Tokens, Pooling, Normierung, Präfixe je Rolle, Quantisierung, Lizenz des Modells, Quelle, Prüfsummen
aller Dateien.

**API-012 MUSS [V]** Beim Laden werden die Prüfsummen geprüft.

**API-013 MUSS [V]** Die Modellkennung im Manifest ist Grundlage für LP-5 (Index und Vektoren tragen sie).

## Kommandozeilenwerkzeug `gopher-embed`

**API-020 MUSS [V]** `fetch <hf-modell> [--revision]`: lädt ein Modell von Hugging Face herunter und erzeugt
ein Modellpaket mit Manifest. Einzige Stelle mit Netzwerkzugriff (LP-7).

**API-021 MUSS [V]** `quantize <paket> <ziel>`: erzeugt ein int8-Modellpaket und meldet die
Qualitätswerte aus ENC-042.

**API-022 MUSS [V]** `embed <paket> [--role] < text`: gibt Embeddings als JSON-Zeilen aus.

**API-023 MUSS [V]** `search <index> <paket> "<anfrage>" [--ns] [--k]`: Suche zum Ausprobieren.

**API-024 MUSS [V]** `bench <paket>`: misst Latenz, Durchsatz und Speicher auf dem aktuellen Rechner.

**API-025 SOLL [V]** `verify <paket>`: prüft ein Paket gegen eingecheckte Referenzwerte, falls vorhanden.

**API-026 SOLL [V]** `inspect <index>`: Namespaces, Anzahl, Modellkennung, Größe.

## Zusammenspiel mit gopher-learn

**API-030 MUSS [V]** gopher-embed hängt nicht von gopher-learn ab (LP-1). Das Zusammenspiel läuft über
`[]float32`/`[]float64` (ENC-071).

**API-031 MUSS [V]** Beispiele für: Klassifikator auf Embeddings trainieren, k-means auf Embeddings,
Drifterkennung auf Ähnlichkeitswerten.

## Einbindung in urbs42 (Abnehmer, zur Orientierung)

**API-040 MUSS [V]** urbs42 nutzt die Bibliothek für: Gedächtnisabruf, Wichtigkeitsschätzung (mit gopher-learn),
Verdichtung, Gerüchteverfolgung, Wissen aus Gesprächen (`match`), Vorlieben-Abgleich, Stimmwächter,
Faktenwächter, Prompt-Auswahl unter Budget, semantischen Cache, Inspektor-Suche und Charaktertreue-Tests.
Details in urbs42 `docs/adr/004-text-und-embedding-bibliothek.md`.

**API-041 MUSS [V]** Daraus folgen die wichtigsten Lastannahmen: Hunderte Namespaces (eine pro Figur),
je einige Tausend bis Zehntausende Einträge; viele kleine Suchen statt weniger großer; häufiges
Einbetten einzelner kurzer Sätze; regelmäßiges atomares Speichern zusammen mit dem Weltstand.
