# 01 – Tokenizer (`tokenize`)

Der Tokenizer zerlegt Text in Token-IDs, genau so wie das Modell es beim Training gelernt hat. Jede
Abweichung verschlechtert die Embeddings unbemerkt. Deshalb ist Übereinstimmung mit der Referenz das
oberste Ziel.

## Format

**TOK-001 MUSS [V]** Laden aus dem Hugging-Face-Format `tokenizer.json`. Nicht unterstützte Bestandteile
führen beim Laden zu einem klaren Fehler mit Namen des Bestandteils, nie zu stillschweigend falschem Verhalten.

**TOK-002 SOLL [V]** Zusätzlich `vocab.txt` (BERT) und `sentencepiece.bpe.model` (XLM-R), falls kein
`tokenizer.json` vorliegt.
*Umgesetzt in v0.6.1 (ADR-015):* `tokenize.LoadDir` nimmt `tokenizer.json`, sonst
`sentencepiece.bpe.model`, sonst `vocab.txt` mit `tokenizer_config.json`; Ergebnis wie `transformers` 4.46.3.

## Pipeline

**TOK-010 MUSS [V]** Die Pipeline folgt dem Aufbau von `tokenizers`: Normalisierer → Vor-Tokenisierer →
Modell → Nachverarbeitung. Jede Stufe ist eine eigene, einzeln testbare Komponente.

**TOK-011 MUSS [V]** Normalisierer: Unicode NFC, NFKC und NFD, Kleinschreibung, Akzente entfernen
(`StripAccents`), BERT-Normalisierer (Steuerzeichen, chinesische Zeichen), `Replace`, `Prepend`, `Sequence`.
Unicode-Normalisierung ohne Fremdpaket; Tabellen werden aus den Unicode-Daten generiert und eingecheckt.

**TOK-012 MUSS [V]** Vor-Tokenisierer: `BertPreTokenizer`, `Whitespace`, `WhitespaceSplit`, `Punctuation`,
`Metaspace` (▁, für SentencePiece), `Sequence`.

**TOK-013 MUSS [V]** Modelle: `WordPiece` (BERT) und `Unigram` (SentencePiece, XLM-R) mit
Viterbi-Zerlegung. Unbekannte Zeichen ergeben das im Modell definierte Unbekannt-Token.

**TOK-014 SOLL [V]** Modell `BPE` (für spätere Modelle, z. B. GTE- oder Qwen-basierte Encoder).
*Umgesetzt in v0.6.1 (ADR-015):* BPE mit ByteLevel (GPT-2, RoBERTa), Präfix/Suffix, `fuse_unk`,
`byte_fallback`; Dropout wird abgelehnt (nicht deterministisch). Geprüft gegen GPT-2. Qwen-Muster mit
`Split`-Regex sind noch nicht unterstützt.

**TOK-015 MUSS [V]** Nachverarbeitung: `TemplateProcessing`, `BertProcessing`, `RobertaProcessing`
(Sondertokens wie `[CLS]`/`[SEP]` bzw. `<s>`/`</s>`), Token-Typ-IDs für Satzpaare.

## Ausgabe

**TOK-020 MUSS [V]** Ergebnis pro Text: Token-IDs, Aufmerksamkeitsmaske, Token-Typ-IDs, Zeichen-Offsets
jedes Tokens im Originaltext (Byte- und Rune-Offsets).

**TOK-021 MUSS [V]** Kürzen auf eine maximale Länge (Standard aus der Modellkonfiguration), mit Angabe,
ob gekürzt wurde. Sondertokens bleiben erhalten.

**TOK-022 MUSS [V]** Satzpaare (Text A, Text B) für Cross-Encoder und NLI (RNK), mit Kürzungsstrategie
`longest_first`.

**TOK-023 MUSS [V]** Stapelverarbeitung mit Auffüllen (Padding) auf die längste Sequenz im Stapel.

**TOK-024 MUSS [V]** Token zählen ohne vollständige Kodierung (`Count(text) int`), schnell genug für
Budgetberechnungen.

**TOK-025 MUSS [V]** Dekodieren von IDs zu Text (für Fehlersuche und Tests).

## Korrektheit

**TOK-030 MUSS [V]** Referenztests gegen `tokenizers` (Python) für jedes unterstützte Modell: IDs und
Offsets müssen exakt übereinstimmen.

**TOK-031 MUSS [V]** Der Testkorpus enthält mindestens: deutsche Alltagssprache, Umlaute und ß,
Großschreibung, lange Komposita („Donaudampfschifffahrtsgesellschaft“), Abkürzungen („z. B.“),
Zahlen, Geldbeträge, Telefonnummern, Uhrzeiten, Emojis, gemischte Sprachen, Tippfehler, Leerzeichenfolgen,
leere Zeichenketten, sehr lange Texte, ungültiges UTF-8.

**TOK-032 MUSS [V]** Ungültiges UTF-8 führt nicht zu Absturz oder Panik, sondern wird wie in der
Referenz behandelt (Ersetzungszeichen) oder mit Fehler gemeldet; das Verhalten ist dokumentiert.

**TOK-033 MUSS [V]** Fuzz-Tests für Laden und Kodieren.

## Leistung

**TOK-040 SOLL [V]** Kodieren eines Satzes (≤ 64 Tokens) unter 20 µs auf einem Kern eines Apple M1,
ohne Speicherallokation im wiederverwendeten Kodierer (Ziel, im Meilenstein messen und festschreiben).

**TOK-041 MUSS [V]** Der Tokenizer ist nach dem Laden unveränderlich und gleichzeitig aus mehreren
Goroutinen nutzbar.
