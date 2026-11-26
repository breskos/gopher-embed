# 04 – Bewertung, Auswahl, Budget, Cache (`pick`)

Paketname `pick` statt `select`, weil `select` ein Go-Schlüsselwort ist (siehe `docs/adr/001-package-name-pick.md`).

Ein Index liefert Ähnliches. Für einen guten Prompt braucht man mehr: die richtige Mischung aus
relevant, aktuell und wichtig, ohne Wiederholungen, passend zum Platz im Prompt.

## Bewertung

**SEL-001 MUSS [V]** Kombinierte Bewertung aus Relevanz (Ähnlichkeit), Aktualität und Wichtigkeit mit
konfigurierbaren Gewichten: `score = w_rel · rel + w_akt · akt + w_wicht · wicht`.

**SEL-002 MUSS [V]** Aktualität als exponentieller Zerfall mit Halbwertszeit; Bezugszeitpunkt wird
übergeben (Simulationszeit, nicht Systemzeit).

**SEL-003 MUSS [V]** Jede Komponente wird vor der Gewichtung auf [0, 1] gebracht (Min-Max über die
Kandidaten oder feste Skala, wählbar).

**SEL-004 MUSS [V]** Die Felder für Zeit und Wichtigkeit werden über Metadatennamen angegeben, nicht fest verdrahtet.

**SEL-005 MUSS [V]** Erklärbarkeit: Für jeden ausgewählten Eintrag werden die Einzelwerte (rel, akt, wicht)
und der Gesamtwert zurückgegeben.

## Vielfalt

**SEL-010 MUSS [V]** MMR-Auswahl mit Parameter λ zwischen Relevanz und Verschiedenheit.

**SEL-011 MUSS [V]** Entfernen von Beinahe-Duplikaten über eine Ähnlichkeitsschwelle; der wichtigere
bzw. neuere Eintrag bleibt (wählbar).

## Budget

**SEL-020 MUSS [V]** Auswahl unter Token-Budget: Einträge werden nach Bewertung genommen, bis das Budget
erschöpft ist. Die Token-Zählung ist eine übergebene Funktion `func(string) int`, weil der Tokenizer des
Ziel-LLM ein anderer ist als der des Encoders.

**SEL-021 MUSS [V]** Mehrere Töpfe mit eigenem Budget in einem Aufruf (z. B. 300 Tokens Erinnerungen,
150 Tokens Fakten, 100 Tokens Reflexionen); übrig gebliebenes Budget kann an andere Töpfe weitergegeben werden.

**SEL-022 SOLL [V]** Ausgabe wahlweise nach Bewertung oder chronologisch sortiert.

## Semantischer Cache

**SEL-030 SOLL [V]** Cache, der zu einer Anfrage (Vektor + Schlüsselmetadaten wie Figur, Aufgabe) ein
früheres Ergebnis liefert, wenn die Ähnlichkeit über einer Schwelle liegt.

**SEL-031 SOLL [V]** Begrenzung nach Anzahl und Alter (Simulationszeit), Verdrängung nach LRU.

**SEL-032 SOLL [V]** Cache-Treffer melden die Ähnlichkeit, damit der Aufrufer entscheiden kann.

**SEL-033 SOLL [V]** Trefferquote und Einsparung als Kennzahlen abrufbar.

## Allgemein

**SEL-040 MUSS [V]** Das Paket arbeitet auf Kandidatenlisten und hängt nicht vom Index ab; es funktioniert
mit Ergebnissen aus jeder Quelle.

**SEL-041 MUSS [V]** Deterministisch: Bei gleichen Werten entscheidet die Kennung über die Reihenfolge.
