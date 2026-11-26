# 05 – Namens- und Mustererkennung (`match`)

Viele Informationen in Texten lassen sich ohne neuronales Netz finden: bekannte Namen, Orte, Telefonnummern,
Beträge, Uhrzeiten. Das Paket ist regelbasiert, schnell und braucht kein Modell.

## Gazetteer

**MAT-001 MUSS [V]** Verzeichnis bekannter Einträge: Kennung, Typ (frei wählbar, z. B. `person`, `ort`,
`betrieb`), Hauptform, Varianten (Spitznamen, Abkürzungen, Vor- und Nachname einzeln).

**MAT-002 MUSS [V]** Suche aller Vorkommen in einem Text in einem Durchlauf (Aho-Corasick), mit Byte- und
Rune-Offsets, Typ und Kennung.

**MAT-003 MUSS [V]** Wortgrenzen werden beachtet („Lea“ findet nicht „Leander“).

**MAT-004 MUSS [V]** Normalisierung für Deutsch: Groß-/Kleinschreibung, ä/ae, ö/oe, ü/ue, ß/ss,
Bindestriche und Leerzeichen in Namen.

**MAT-005 MUSS [V]** Einfache deutsche Beugung: Genitiv-s und Apostroph („Leas“, „Jonas'“),
Endungen bei Ortsnamen („im Café Krone“). Konfigurierbare Endungsliste.

**MAT-006 MUSS [V]** Überlappende Treffer werden aufgelöst: längster Treffer gewinnt, bei Gleichstand der
spezifischere Typ (Reihenfolge konfigurierbar).

**MAT-007 MUSS [V]** Mehrdeutige Treffer (zwei Personen namens „Jonas“) werden mit allen Kandidaten
gemeldet; die Auflösung entscheidet der Aufrufer.

**MAT-008 MUSS [V]** Einträge zur Laufzeit hinzufügen und entfernen; der Automat wird inkrementell oder
bei Bedarf neu gebaut, Lesen bleibt währenddessen möglich.

## Unscharfe Suche

**MAT-010 SOLL [V]** Tippfehlertolerante Suche (Damerau-Levenshtein) mit längenabhängiger Schwelle
(z. B. 0 Fehler bis 4 Zeichen, 1 Fehler bis 8, sonst 2).

**MAT-011 SOLL [V]** Unscharfe Treffer werden als solche markiert und mit Abstand gemeldet.

**MAT-012 KANN [V]** Phonetischer Abgleich für Deutsch (Kölner Phonetik).

## Muster

**MAT-020 MUSS [V]** Eingebaute Muster mit normalisiertem Wert:
- Telefonnummern (deutsche Schreibweisen, Format konfigurierbar, damit eine Spielwelt eigene Formate haben kann)
- Geldbeträge („12,50 €“, „zwölf Euro“ als KANN), Wert in Cent
- Uhrzeiten („halb acht“, „19:30“, „um sieben“), Wert als Minuten seit Mitternacht
- Datumsangaben und relative Angaben („morgen“, „nächsten Freitag“), aufgelöst gegen ein übergebenes Bezugsdatum
- Zahlen in Ziffern und einfachen Zahlwörtern

**MAT-021 MUSS [V]** Eigene Muster registrierbar (regulärer Ausdruck + Umwandlungsfunktion).

**MAT-022 MUSS [V]** Mehrdeutige Uhrzeiten („um sieben“) werden mit allen Lesarten gemeldet.

## Allgemein

**MAT-030 MUSS [V]** Kein Modell, keine Embeddings nötig (LP-6).

**MAT-031 MUSS [V]** Testkorpus mit deutschen Sätzen und erwarteten Treffern; Fuzz-Tests.

**MAT-032 SOLL [V]** Ziel: 1.000 Einträge im Verzeichnis, Satz mit 30 Wörtern, unter 10 µs (Apple M1).
