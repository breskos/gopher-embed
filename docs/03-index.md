# 03 – Vektorindex (`index`)

Der Index speichert Vektoren mit Kennung und Metadaten und findet die ähnlichsten zu einer Anfrage.

## Datenmodell

**IDX-001 MUSS [V]** Ein Eintrag hat: Kennung (String, eindeutig im Namespace), Vektor, Metadaten.

**IDX-002 MUSS [V]** Metadaten sind typisiert: Zeichenketten, Ganzzahlen, Gleitkommazahlen,
Zeitstempel, Wahrheitswerte und Zeichenkettenlisten (Tags). Kein beliebiges JSON.

**IDX-003 MUSS [V]** Namespaces: Ein Index ist in getrennte Bereiche aufgeteilt. Eine Suche sieht nur die
angegebenen Namespaces. In urbs42 hat jede Figur ihren eigenen Namespace, damit Wissen technisch nicht
zwischen Figuren durchsickert.

**IDX-004 MUSS [V]** Suche über mehrere Namespaces in einem Aufruf (z. B. Figur + gemeinsame Welt-Fakten),
Ergebnis enthält den Namespace jedes Treffers.

**IDX-005 MUSS [V]** Jeder Index trägt Modellkennung und Dimension (LP-5). Einfügen oder Suchen mit
abweichender Dimension oder Modellkennung ist ein Fehler.

## Operationen

**IDX-010 MUSS [V]** Einfügen, Ersetzen (gleiche Kennung), Löschen, Abrufen per Kennung, Anzahl, Iteration.

**IDX-011 MUSS [V]** Suche: Top-k nach Kosinus (bzw. Skalarprodukt bei normierten Vektoren), optional
mit Mindestähnlichkeit. Ergebnis: Kennung, Namespace, Ähnlichkeit, Metadaten.

**IDX-012 MUSS [V]** Metadatenfilter in der Suche: Gleichheit, Ungleichheit, Bereiche (`<`, `<=`, `>`, `>=`),
`in`, Tag enthalten, Verknüpfung mit `und`/`oder`/`nicht`. Gefiltert wird während der Suche, nicht danach,
damit k Treffer geliefert werden, wenn es sie gibt.

**IDX-013 MUSS [V]** Stapelsuche: mehrere Anfragen in einem Aufruf, parallel ausgeführt.

**IDX-014 MUSS [V]** Ganze Namespaces löschen, kopieren und umbenennen (z. B. wenn eine Figur die Stadt verlässt).

**IDX-015 MUSS [V]** Gleichzeitiges Lesen aus vielen Goroutinen; Schreiben sicher gegenüber Lesern.

## Suchverfahren

**IDX-020 MUSS [V]** Exakte Suche (Brute Force) als Grundverfahren. Sie ist die Referenz für alle
Näherungsverfahren und bei kleinen Namespaces (Standard: < 5.000 Einträge) automatisch aktiv.

**IDX-021 SOLL [V]** HNSW als Näherungsverfahren für große Namespaces, mit konfigurierbaren Parametern
(M, efConstruction, efSearch) und Seed für reproduzierbaren Aufbau.

**IDX-022 SOLL [V]** Qualitätsgrenze HNSW: Recall@10 ≥ 0,95 gegenüber exakter Suche bei 100.000 Vektoren
mit 384 Dimensionen in Standardeinstellung.

**IDX-023 MUSS [V]** Das Verfahren ist pro Namespace transparent: Aufrufer bemerken nur Geschwindigkeit,
nicht die API.

## Speicher

**IDX-030 MUSS [V]** Vektoren wahlweise in float32 oder int8 (Skala pro Vektor) gespeichert. Bei int8
werden die besten Kandidaten optional mit float32 nachbewertet, wenn die float32-Vektoren vorliegen.

**IDX-031 MUSS [V]** Gelöschte Einträge werden markiert und durch Verdichtung entfernt; Verdichtung
läuft auf Aufruf oder automatisch ab einem Anteil gelöschter Einträge.

## Persistenz

**IDX-040 MUSS [V]** Speichern und Laden in eine Datei pro Index (oder ein Verzeichnis mit einer Datei pro
Namespace, wählbar). Versioniertes Format mit Prüfsumme.

**IDX-041 MUSS [V]** Atomares Speichern: Schreiben in temporäre Datei, dann umbenennen. Ein Absturz
während des Speicherns hinterlässt den vorherigen gültigen Stand.

**IDX-042 MUSS [V]** Deterministische Ausgabe: gleicher Inhalt, gleiche Datei (stabile Reihenfolge).
*Abweichung seit v0.9 (ADR-010):* Namespaces mit HNSW-Graph werden in Speicherreihenfolge mit Graph
geschrieben; ihre Datei hängt auch von der Einfügereihenfolge ab. Namespaces ohne Graph bleiben
byteidentisch.

**IDX-043 MUSS [V]** Neuaufbau: Eine Funktion baut einen Index aus einer Folge von (Kennung, Text,
Metadaten) und einem Encoder neu auf (LP-5). Fortschritt und Abbruch über `context.Context`.

**IDX-044 MUSS [V]** Laden prüft Format, Version, Prüfsumme und Modellkennung; beschädigte Dateien
liefern einen Fehler, nie eine Panik. Fuzz-Tests für den Lader.

## Leistung

**IDX-050 SOLL [V]** Ziele auf einem Apple M1 (im Meilenstein messen und festschreiben):
exakte Suche in 10.000 Vektoren × 384 Dimensionen unter 1 ms; HNSW-Suche in 100.000 Vektoren unter 1 ms;
Laden von 100.000 Vektoren unter 200 ms.
