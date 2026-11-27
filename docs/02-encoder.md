# 02 – Encoder (`encoder`, `vec`)

Der Encoder rechnet die Vorwärtsrechnung eines Transformer-Encoders und erzeugt Satz-Embeddings.

## Architekturen

**ENC-001 MUSS [V]** BERT-Architektur (`BertModel`): Wort-, Positions- und Token-Typ-Embeddings,
LayerNorm, Multi-Head-Self-Attention, Feed-Forward, Residualverbindungen.

**ENC-002 MUSS [V]** XLM-RoBERTa-Architektur (`XLMRobertaModel`), inklusive der Positions-IDs ab
`padding_idx + 1` und ohne Token-Typ-Abhängigkeit, wie in der Referenz.

**ENC-003 MUSS [V]** Alle relevanten Werte kommen aus `config.json`: Schichtanzahl, verdeckte Größe,
Köpfe, Zwischengröße, Aktivierung (`gelu` exakt mit erf, `gelu_new`/tanh-Näherung, `relu`),
`layer_norm_eps`, maximale Positionen, Vokabulargröße. Nicht unterstützte Werte führen beim Laden zu
einem klaren Fehler.

**ENC-004 SOLL [V]** Erweiterbar für weitere Architekturen (z. B. NomicBERT, GTE mit RoPE), ohne die
bestehenden zu verändern.

## Gewichte

**ENC-010 MUSS [V]** Laden aus `safetensors` (float32, float16, bfloat16; Umrechnung in float32 beim
Laden). Eigener Parser, ohne Fremdpaket.

**ENC-011 MUSS [V]** Prüfung beim Laden: alle erwarteten Tensoren vorhanden, Formen passen zur
Konfiguration, keine NaN- oder Unendlich-Werte. Fehlende oder überzählige Tensoren werden mit Namen gemeldet.

**ENC-012 MUSS [V]** Eigenes kompaktes Binärformat für bereits quantisierte Modelle (Version im Kopf,
Prüfsumme), damit int8-Modelle schnell und klein geladen werden.

**ENC-013 SOLL [V]** Speichersparendes Laden über Memory-Mapping, wo das Betriebssystem es erlaubt,
mit Rückfall auf normales Lesen.
*Umgesetzt in v0.6.1 (ADR-016):* `model.gemb` wird unter macOS, Linux und BSD eingeblendet, sonst
gelesen; `encoder.WithoutMemoryMap()` erzwingt Lesen. Der Index wird noch gelesen (v0.9).

## Rechnung

**ENC-020 MUSS [V]** Aufmerksamkeitsmaske wird korrekt angewendet; aufgefüllte Positionen beeinflussen
das Ergebnis nicht. Ein Text liefert einzeln und im Stapel dasselbe Embedding.

**ENC-021 MUSS [V]** Pooling: Mittelwert über gültige Tokens, CLS-Token, und Konfiguration aus
`modules.json`/`1_Pooling/config.json` von sentence-transformers.

**ENC-022 MUSS [V]** L2-Normierung optional, Standard laut Modellpaket.

**ENC-023 MUSS [V]** Stapelverarbeitung mit Sortierung nach Länge, damit wenig aufgefüllt werden muss.
Die Reihenfolge der Ergebnisse entspricht der Eingabe.

**ENC-024 MUSS [V]** Parallelisierung über alle Kerne (Stapel und große Matrixmultiplikationen), mit
bit-identischem Ergebnis für jede Anzahl von Kernen (LP-4).

**ENC-025 MUSS [V]** Optimierte Kerne in purem Go: Skalarprodukte mit mehreren Akkumulatoren und FMA,
cachefreundliche Blockung (vergleichbar mit gopher-learn).

**ENC-026 MUSS [V]** Abbruch über `context.Context` zwischen Schichten und Stapeln.

**ENC-027 MUSS [V]** Lange Texte: Kürzen (Standard) oder Zerlegen in überlappende Abschnitte mit
konfigurierbarer Länge und Überlappung; Abschnitts-Embeddings werden einzeln zurückgegeben oder
gemittelt, je nach Aufruf.

## Rollen und Präfixe

**ENC-030 MUSS [V]** Rollen `Query` und `Passage`. Das Modellpaket legt fest, welcher Präfix je Rolle
vorangestellt wird (z. B. `query: ` und `passage: ` bei E5). Aufrufer müssen Präfixe nicht kennen.

**ENC-031 SOLL [V]** Weitere Rollen über das Manifest erweiterbar (z. B. Anweisungspräfixe für
instruktionsbasierte Modelle).

## Quantisierung

**ENC-040 MUSS [V]** int8-Quantisierung der linearen Schichten mit Skalen pro Ausgabekanal; Aktivierungen
dynamisch pro Zeile quantisiert, Akkumulation in int32.
*Angepasst in v0.4 (ADR-013):* nur die Gewichte werden int8 gespeichert, gerechnet wird in float32. In reinem Go
(OFE-03) ist int8×int8 4,5× langsamer als float32; die Gewichtsquantisierung erreicht die Speicherersparnis
bei fast gleicher Geschwindigkeit und besserer Genauigkeit.

**ENC-041 MUSS [V]** Auch die Embedding-Tabelle kann int8 gespeichert werden (bei mehrsprachigen
Modellen ist sie der größte Teil des Modells).

**ENC-042 MUSS [V]** Qualitätsgrenze: Auf dem Referenzkorpus liegt die Kosinusähnlichkeit zwischen
int8- und float32-Embedding im Mittel ≥ 0,99 und im schlechtesten Fall ≥ 0,97. Die Rangfolge einer
Testsuche (Recall@10) weicht um höchstens 2 Prozentpunkte ab.

**ENC-043 MUSS [V]** Quantisieren ist ein Offline-Schritt im CLI-Werkzeug (API), das Ergebnis ein Modell
im Format aus ENC-012.

## Korrektheit

**ENC-050 MUSS [V]** Referenztests gegen sentence-transformers: Für jedes unterstützte Modell liegt im
float32-Modus die Kosinusähnlichkeit zum Referenzvektor bei ≥ 0,9999, die maximale absolute Abweichung
pro Komponente unter 1e-4.

**ENC-051 MUSS [V]** Referenzwerte werden mit einem Skript (`scripts/reference/`, Python) erzeugt und
als komprimierte Testdaten eingecheckt. Das Skript nennt die verwendeten Versionen.

**ENC-052 MUSS [V]** Ein kleines Testmodell (zufällig initialisiert, wenige Schichten, wenige KB) liegt im
Repository, damit Unit-Tests ohne Download laufen. Tests mit echten Modellen laufen in der CI mit
zwischengespeicherten Modelldateien.

**ENC-053 MUSS [V]** Qualitätstest Deutsch: eine kleine Sammlung deutscher Satzpaare mit erwarteter
Rangfolge (ähnlich/unähnlich) als Plausibilitätsprüfung jedes Modells.

## Unterstützte Modelle

**ENC-060 MUSS [V]** Mindestens eines der folgenden Modelle wird vollständig unterstützt und getestet:
`intfloat/multilingual-e5-small` (XLM-R, 384 Dimensionen) oder
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (XLM-R, 384 Dimensionen).
Standardmodell ist `multilingual-e5-small` (OFE-01 entschieden [E], ADR-009).

**ENC-061 SOLL [V]** `BAAI/bge-m3` (XLM-R large, 1024 Dimensionen) als größere, genauere Option.

**ENC-062 SOLL [V]** Ein englisches BERT-Modell (z. B. `all-MiniLM-L6-v2`) als kleiner Referenzfall für BERT.

## Paket `vec`

**ENC-070 MUSS [V]** Hilfsfunktionen für `[]float32`: Skalarprodukt, Kosinus, L2-Norm, Normieren,
Mittelwert, gewichteter Mittelwert, Zentroid, Medoid, Abstand.

**ENC-071 MUSS [V]** Umwandlung `[]float32` ↔ `[]float64` für gopher-learn, ohne zusätzliche Allokation,
wenn ein Zielpuffer übergeben wird.

**ENC-072 SOLL [V]** int8-Quantisierung einzelner Vektoren (Skala pro Vektor) für den Index (IDX-030).
