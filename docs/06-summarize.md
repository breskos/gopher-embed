# 06 – Sätze, Gruppen, Zusammenfassung (`summarize`)

*Umgesetzt in v0.8 (ADR-018), außer SUM-030 (KANN).*

Werkzeuge, um viele Texte zu ordnen und zu verdichten, ohne ein LLM zu fragen.

## Satzzerlegung

**SUM-001 MUSS [V]** Zerlegung deutscher Texte in Sätze mit Offsets.

**SUM-002 MUSS [V]** Abkürzungen, Ordinalzahlen, Datumsangaben, Uhrzeiten, Dezimalzahlen, Auslassungspunkte
und wörtliche Rede („Er sagte: „Komm her!“ Dann ging er.“) werden korrekt behandelt. Abkürzungsliste erweiterbar.

**SUM-003 SOLL [V]** Englisch als zweite Sprache.

## Gruppierung

**SUM-010 MUSS [V]** Schwellenbasierte Gruppierung von Vektoren (Einträge, die einander ähnlicher als die
Schwelle sind, landen in einer Gruppe), deterministisch.

**SUM-011 SOLL [V]** Agglomeratives Clustering (Average Linkage) mit Abbruch nach Schwelle oder Gruppenanzahl.

**SUM-012 MUSS [V]** Pro Gruppe: Mitglieder, Zentroid, Medoid (repräsentativster Eintrag), innere Ähnlichkeit.

**SUM-013 MUSS [V]** k-means wird nicht nachgebaut. Die Dokumentation zeigt, wie man k-means aus
gopher-learn auf Embeddings anwendet (ENC-071).

## Extraktive Zusammenfassung

**SUM-020 MUSS [V]** TextRank auf Embedding-Ähnlichkeit: Aus einer Menge von Sätzen oder Einträgen werden
die zentralsten ausgewählt.

**SUM-021 MUSS [V]** Begrenzung nach Anzahl Sätzen oder Token-Budget (wie SEL-020).

**SUM-022 MUSS [V]** Die gewählten Sätze erscheinen in ursprünglicher Reihenfolge.

**SUM-023 SOLL [V]** Gewichtung zusätzlicher Faktoren (Wichtigkeit, Aktualität) in der Zentralität.

**SUM-024 SOLL [V]** Redundanz wird vermieden (MMR, SEL-010).

## Themen

**SUM-030 KANN [V]** Themenbezeichnung einer Gruppe aus den häufigsten aussagekräftigen Wörtern
(TF-IDF, deutsche Stoppwortliste).
