# 07 – Cross-Encoder und Folgerungsmodell (`rerank`, `nli`)

Ausbaustufe. Beide Modelle bewerten ein Textpaar gemeinsam statt zwei getrennte Vektoren zu vergleichen.
Das ist genauer, aber langsamer, deshalb nur für die besten Kandidaten.

## Reranking

**RNK-001 KANN [V]** Cross-Encoder auf Basis der Encoder-Architekturen (ENC-001/002) mit
Klassifikationskopf; Eingabe ist ein Satzpaar (TOK-022), Ausgabe eine Relevanzzahl.

**RNK-002 KANN [V]** Nachbewertung einer Trefferliste aus dem Index; nur die ersten n werden neu bewertet.

**RNK-003 KANN [V]** Referenztests gegen sentence-transformers `CrossEncoder` wie ENC-050.

## Folgerung / Widerspruch (NLI)

**RNK-010 KANN [V]** Modell für die Klassen Folgerung, Widerspruch, neutral für ein Paar (Prämisse, Hypothese).

**RNK-011 KANN [V]** Einsatz: Prüfen, ob eine Behauptung einem bekannten Fakt widerspricht
(in urbs42: Faktenwächter gegen die Welt-Bibel).

**RNK-012 KANN [V]** Ausgabe als Wahrscheinlichkeiten der drei Klassen.

**RNK-013 KANN [V]** Ein mehrsprachiges Modell mit unterstützter Architektur wird gesucht und dokumentiert.
Viele gute NLI-Modelle nutzen DeBERTa; das würde eine weitere Architektur erfordern (siehe OFE-04).

## Klassifikationsköpfe

**RNK-020 MUSS [V]** Eigene Klassifikatoren auf Embeddings (z. B. Tonfall, Äußerungsart, Wichtigkeit)
werden nicht in gopher-embed gebaut, sondern mit gopher-learn trainiert. gopher-embed liefert dafür ein
lauffähiges Beispiel (`examples/classify`) von Text über Embedding bis zur gelernten Klasse.
