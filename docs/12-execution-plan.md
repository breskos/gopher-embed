# 12 – Execution Plan

Stand: 2026-11-26. Grundlage: `CLAUDE.md`, `docs/00`–`11`, Repo-Zustand nach Commit `a5c7465`
(nur Anforderungen, `go.mod`, `LICENSE`, `NOTICE`, `README.md`, `.gitignore`; kein Go-Code).

Dieser Plan setzt die Roadmap (`11-roadmap.md`) in konkrete Arbeitspakete um. Er ändert keine
Anforderung. Wo eine Anforderung technisch fraglich ist, steht das unter „Befunde“, mit Vorschlag.
Entscheidungen, die der Auftraggeber treffen muss, stehen gesammelt unter „Entscheidungsbedarf“.

---

## 1. Befunde vor Beginn

Diese Punkte sind beim Lesen der Anforderungen aufgefallen. Sie betreffen frühe Meilensteine und sollten
geklärt sein, bevor der zugehörige Code entsteht.

### B1 – `select` ist kein gültiger Paketname (blockierend, v0.1)

`select` ist ein Go-Schlüsselwort; `package select` kompiliert nicht (`expected 'IDENT', found 'select'`,
geprüft mit Go 1.27). Das Paket aus `04-select.md` braucht einen anderen Namen. Die Präfix-ID `SEL`
kann bleiben.

**Entschieden (2026-11-26): `pick`.** Der Auftraggeber hat die Wahl der Umsetzung überlassen.
Aufrufe wie `pick.MMR`, `pick.Budget`, `pick.NewCache`. Festgehalten in `docs/adr/001-package-name-pick.md`, README und Docs angepasst.

### B2 – Beide Kandidaten-Standardmodelle sind BERT-Architektur mit Unigram-Tokenizer (v0.2/v0.3)

`ENC-060` nennt `multilingual-e5-small` und `paraphrase-multilingual-MiniLM-L12-v2` als „XLM-R“.
**Bestätigt (v0.1, ADR-003):** Beide haben in `config.json` `model_type: "bert"` / `BertModel`
(12 Schichten, 384 Dimensionen), nutzen aber den **XLM-R-SentencePiece-Tokenizer** (Unigram,
250.037 Tokens). Die echte `XLMRobertaModel`-Architektur (ENC-002) braucht erst `bge-m3` (ENC-061).

Folgen für die Reihenfolge:
- v0.2 muss **Unigram** zuerst fertig haben (nicht WordPiece), sonst ist keines der Kandidatenmodelle nutzbar.
- v0.3 kann mit BERT (ENC-001) ein Kandidatenmodell vollständig liefern; XLM-R (ENC-002) ist dann der
  kleinere zweite Schritt (andere Positions-IDs, keine Token-Typen).
- `config.json`, Pooling, `modules.json` und `tokenizer.json` sind geprüft (ADR-003).

### B3 – Normalisierer `Precompiled` fehlt in TOK-011 (v0.2)

**Bestätigt (v0.1, ADR-003):** Beide Kandidaten nutzen `Precompiled`, e5 zusätzlich `Replace` mit Regex.
`Metaspace` steht im alten Format `add_prefix_space` und muss ebenfalls gelesen werden.

Hugging-Face-`tokenizer.json`-Dateien, die aus SentencePiece-Modellen konvertiert wurden (XLM-R und
damit beide Kandidaten), verwenden in der Regel den Normalisierer `Precompiled` mit eingebetteter
`precompiled_charsmap` (Double-Array-Trie aus SentencePiece). Ohne ihn scheitert TOK-001 beim Laden
(korrekt, aber nutzlos) oder TOK-030 bei Sonderzeichen. Vorschlag: `Precompiled` als MUSS-Bestandteil
von TOK-011 behandeln. Ebenso prüfen, ob `Strip`, `Lowercase`, `Replace` mit Regex-Muster benötigt werden
(Regex nur über `regexp` der Standardbibliothek – Abweichungen zur Oniguruma-Syntax von `tokenizers`
müssen bei Bedarf als nicht unterstützt gemeldet werden).

### B4 – Leistungsziel NFA-010 ist in skalarem Go nicht erreichbar (v0.4)

**Gemessen in v0.1 (ADR-008):** Eine 4×4-Registerkachel in purem Go erreicht auf dem M1 ≈ 24 GFLOP/s
auf einem Kern (nahe am skalaren FMA-Maximum) und 52–84 GFLOP/s auf allen Kernen. Die ursprüngliche
Schätzung von 5–10 GFLOP/s war zu pessimistisch.

Ein 12-schichtiges 384er-Modell braucht ≈ 42 MFLOP pro Token:

| Satzlänge | Rechenaufwand | 1 Kern (24 GFLOP/s) | alle Kerne (~65 GFLOP/s) | Ziel NFA-010 |
|---|---|---|---|---|
| 16 Tokens | ≈ 0,7 GFLOP | ≈ 28 ms | ≈ 10 ms | < 20 ms (1 Kern) |
| 64 Tokens | ≈ 2,7 GFLOP | ≈ 113 ms | ≈ 42 ms | < 20 ms (1 Kern) |

Dazu kommen 10–20 % für Attention, LayerNorm und GELU. NFA-011 (200 kurze Sätze/s) liegt in skalarem
Go bei ≈ 100 Sätzen/s. NEON/AVX2-Assembler (OFE-03) könnte 2–4× auf einem Kern bringen. int8 beschleunigt
skalares Go kaum, halbiert aber Speicher und Modellgröße.

Vorschlag (ADR-008): Ziele für v0.4 in purem Go auf < 40 ms (16 Tokens, 1 Kern), < 15 ms (alle Kerne)
und ≥ 80 Sätze/s festlegen, oder Assembler erlauben und die ursprünglichen Ziele anstreben (D2, D3).
Für urbs42 mildern Stapelbildung und der semantische Cache (SEL-030) die Latenz ab.

TOK-040 (< 20 µs) und IDX-050 (exakte Suche 10.000 × 384 in < 1 ms, ≈ 7,7 MFLOP) erscheinen erreichbar,
IDX-050 eher knapp und mit int8-Speicher leichter.

### B5 – Bit-Identität und FMA (LP-4, ENC-024, ENC-025)

Der Go-Compiler darf `x*y + z` auf arm64 (u. a.) zu FMA verschmelzen, auf amd64 nicht. Ergebnisse sind
also **zwischen Architekturen** nicht bit-identisch, wohl aber zwischen unterschiedlichen Kernanzahlen auf
derselben Architektur, wenn die Reduktionsreihenfolge fest ist. Vorschlag (ADR-002):
- Determinismus gilt pro `GOARCH`; Referenztests prüfen mit Toleranz (ENC-050), nicht bit-genau.
- Parallelisierung nur über unabhängige Ausgaben (Zeilen/Spalten-Blöcke, Stapel-Elemente), nie über eine
  geteilte Reduktion. Damit ist das Ergebnis unabhängig von `GOMAXPROCS`.
- FMA explizit über `math.FMA` (float64) oder bewusst nicht; Test, der dasselbe Embedding mit
  `GOMAXPROCS=1` und `=N` vergleicht (bit-genau).

### B6 – Unicode-Version (TOK-011, TOK-012)

`tokenizers` (Rust) nutzt eigene Unicode-Tabellen (Crates `unicode-normalization`, `unicode_categories`).
Das Go-Paket `unicode` hat eine eigene Unicode-Version. Abweichende Versionen ergeben abweichende
Zerlegungen bei neueren Zeichen (Emojis, TOK-031). Vorschlag: Generator unter `internal/unicodedata/gen`
erzeugt NFC/NFD/NFKC/NFKD-Tabellen **und** die Kategorien für Satzzeichen/Steuerzeichen aus den
Unicode-Daten genau der Version, die die Referenz nutzt. Version in ADR-004 und im Generator festhalten.
Die UCD-Dateien werden einmalig lokal heruntergeladen, nur das generierte Go wird eingecheckt.

### B7 – Testmodell „wenige KB“ (ENC-052)

Mit dem echten 250k-Vokabular ist kein Modell „wenige KB“ groß. Das Testmodell bekommt ein eigenes,
kleines Vokabular (z. B. 500 Tokens WordPiece und ein kleines Unigram), 2 Schichten, Dimension 32.
Referenzwerte dafür erzeugt dasselbe Python-Skript (mit `transformers`, zufällig initialisiert mit Seed,
gespeichert als safetensors). So laufen alle Unit-Tests ohne Download.

### B8 – Werkzeuge in der CI ohne Abhängigkeit im Modul (NFA-001, NFA-033, NFA-014)

`staticcheck` und `benchstat` sind keine Bibliotheks-Abhängigkeiten. Sie werden in der CI per
`go run honnef.co/go/tools/cmd/staticcheck@<version>` bzw. `golang.org/x/perf/cmd/benchstat@<version>`
ausgeführt, **nicht** über die `tool`-Direktive in `go.mod` (die würde `require`-Einträge erzeugen).
`go.mod` bleibt ohne `require`.

Benchmark-Vergleiche auf geteilten CI-Runnern schwanken stark. Vorschlag: `benchstat` mit Schwelle
(z. B. 10 %, p < 0,05), mehrere Läufe (`-count=10`), zunächst als Warnung; blockierend erst, wenn die
Streuung gemessen ist oder ein fester Runner existiert.

### B9 – Fehlertypen über Paketgrenzen (API-003 vs. LP-6)

`ErrDimensionMismatch` oder `ErrCorruptFile` werden in mehreren Paketen gebraucht. Ein gemeinsames
öffentliches Fehlerpaket würde alle Pakete daran koppeln (zulässig, da Blatt-Paket ohne Abhängigkeiten).
Vorschlag (ADR-005): Jedes Paket exportiert seine eigenen Sentinel-Fehler; `embed` re-exportiert die
wichtigsten als Aliase (`var ErrModelMismatch = index.ErrModelMismatch`). Alternative: Blatt-Paket
`gerr`. Beides erfüllt `errors.Is`.

---

## 2. Entscheidungsbedarf

| # | Frage | Bezug | Benötigt bis | Vorschlag |
|---|---|---|---|---|
| D1 | ~~Neuer Name für `select`~~ | B1 | erledigt | **entschieden: `pick`** (ADR-001) |
| D2 | Leistungsziele nach Spike neu festlegen | B4, NFA-010/011 | v0.4 | Messung liegt vor (ADR-008): < 40 ms / < 15 ms / ≥ 80 Sätze/s in purem Go |
| D3 | ~~Go-Assembler für Kerne~~ | OFE-03, NFA-004 | erledigt | **entschieden [E]: reines Go**; Zielsystem Mac Studio / Mac mini |
| D4 | ~~Standardmodell~~ | OFE-01 | erledigt | **entschieden [E]: `multilingual-e5-small`** (ADR-009) |
| D5 | ~~Standard-Indexformat~~ | OFE-05 | erledigt | **entschieden [E]: Verzeichnis mit einer Datei pro Namespace**; eine Datei bleibt wählbar |
| D6 | Matryoshka-Kürzung | OFE-06 | v0.5 | als Option im Modellpaket vorsehen, nicht Standard |
| D7 | Sprachen für Satzzerlegung/Muster | OFE-08 | v0.7 | **Entschieden [E] 2026-11-27:** Deutsch + Englisch; Sprache als austauschbare Regel-Tabelle (`match.Language`, v0.7) |
| D8 | NLI-Modell / DeBERTa | OFE-04 | v0.10 | **Entschieden [E] 2026-11-28: mDeBERTa-v3 multilingual** (PAWS-X-Test F1 0,75 gegenüber 0,64 für XLM-R-large); DeBERTa-v2-Architektur muss in Go gebaut werden |
| D9 | CI-Plattform und Modell-Cache | NFA-031 | v0.1 | GitHub Actions, `actions/cache` für `models/`, Download per `gopher-embed fetch` (ab v0.3) |

OFE-02 (Repo-Name) und OFE-07 (Dach-Repo) blockieren nichts; Modulpfad bleibt
`github.com/breskos/gopher-embed`.

---

## 3. Architektur-Gerüst

### Verzeichnisstruktur (Ziel v1.0)

```
gopher-embed/
├── tokenize/                 TOK – Pipeline, Normalizer, PreTokenizer, Model, PostProcessor
├── encoder/                  ENC – BERT, XLM-R, safetensors, Pooling, int8
├── vec/                      ENC-070..072 – Vektor-Hilfen
├── index/                    IDX – Namespaces, Filter, Brute Force, HNSW, Persistenz
├── pick/                     SEL – Scoring, MMR, Duplikate, Budget-Töpfe, Cache   
├── match/                    MAT – Gazetteer (Aho-Corasick), Fuzzy, Muster
├── summarize/                SUM – Satzzerlegung, Gruppierung, TextRank
├── rerank/, nli/             RNK – später
├── embed/                    API – Load, Embedder-Interface, Manifest, Fehler-Aliase
├── cmd/gopher-embed/         API-020..026 – CLI
├── internal/
│   ├── unicodedata/          generierte Tabellen (+ gen/)
│   ├── kernels/              Matmul, Dot, int8-Kerne (+ asm hinter Build-Tag, falls D3)
│   ├── fileformat/           Header, Version, Prüfsumme, atomares Schreiben (ENC-012, IDX-040/041)
│   ├── safetensors/          Parser (ENC-010)
│   └── testcorpus/           Laden des deutschen Testkorpus
├── testdata/                 Testkorpus, Mini-Modell, komprimierte Referenzwerte
├── scripts/reference/        Python-Skript + requirements.txt mit fixen Versionen (ENC-051)
├── examples/                 classify, kmeans, drift, retrieval (API-031, RNK-020)
└── docs/adr/                 Architekturentscheidungen
```

### Abhängigkeiten zwischen Paketen (LP-6)

```
vec, tokenize, match            ← Blätter, kein Modell nötig
encoder   → vec, internal/*
index     → vec, internal/fileformat          (Neuaufbau IDX-043 über lokal definiertes Interface,
                                                nicht über import von embed/encoder)
pick      → vec                               (arbeitet auf Kandidatenlisten, SEL-040)
summarize → vec, (pick für MMR, SUM-024)      Satzzerlegung ohne vec nutzbar
embed     → tokenize, encoder, vec
cmd       → alles
```

Ein Test (`go list -deps`) stellt sicher, dass `match`, `tokenize`, `index`, `pick` kein `encoder`
importieren.

### Geplante ADRs

| ADR | Thema |
|---|---|
| 001 | Paketname statt `select` (B1) |
| 002 | Determinismus, FMA, Parallelisierung (B5) |
| 003 | Kandidatenmodelle: Architektur und Tokenizer verifiziert (B2) |
| 004 | Unicode-Version und Tabellengenerator (B6) |
| 005 | Fehlertypen über Paketgrenzen (B9) |
| 006 | Format der Referenz-Testdaten |
| 007 | Binärformat Modell (ENC-012) und Index (IDX-040), gemeinsamer Header |
| 008 | Kernel-Strategie, Ergebnis Spike, Assembler ja/nein (D3) |
| 009 | Standardmodell (D4) |
| 010 | HNSW-Parameter und Reproduzierbarkeit |
| 011 | Kompatibilitätsentscheidungen des Tokenizers (v0.2) |
| 012 | Vorwärtsrechnung ohne Padding, Textvorbereitung wie sentence-transformers (v0.3) |
| 013 | int8 nur für Gewichte (v0.4) |
| 014 | Vektorindex: Aufbau, Reihenfolge, Dateiformat (v0.5) |
| 015 | Tokenizer-Lader und BPE (v0.6.1) |
| 016 | Wiederverwendung von Arbeitsspeicher, Memory-Mapping (v0.6.1) |
| 017 | Namens- und Mustererkennung (v0.7) |
| 018 | Satzzerlegung, Gruppierung und extraktive Zusammenfassung (v0.8) |
| 010 | HNSW-Parameter, Graph-Persistenz, Mapping (v0.9) — siehe ADR-010 (Abweichung von IDX-042) |
| 019 | DeBERTa-v2-Vorwärtsrechnung und Klassifikationskopf (v0.10) |

---

## 4. Meilensteine

Allgemeine Abnahme jedes Meilensteins (Definition of Done):
- `go build ./...` für linux/amd64, linux/arm64, darwin/arm64, windows/amd64, linux/386 (NFA-003)
- `go test -race ./...`, `go vet`, `staticcheck`, `gofmt -l` ohne Befund (NFA-022, NFA-033)
- Abdeckung der neuen Kernpakete ≥ 85 % (NFA-030)
- Fuzz-Ziele für jeden neuen Lader/Parser, in der CI mit kurzer `-fuzztime` (NFA-021)
- `Example…`-Funktionen für jedes neue Paket (NFA-032)
- Benchmarks für neue Hot Paths (NFA-014); Ergebnis in `docs/performance.md`
- README und CHANGELOG aktualisiert, Tag `v0.x.0` (NFA-042)
- Anforderungs-IDs in Testnamen/Kommentaren (`// TOK-030`)

### v0.1 – Fundament

Ziel: Gerüst, CI, `vec`, Referenz-Pipeline, Testkorpus, Klärung der Befunde.

| # | Arbeitspaket | IDs |
|---|---|---|
| 1.1 | Kandidatenmodelle lokal laden, `config.json`/`tokenizer.json` auswerten: Architektur, Normalisierer, Pre-Tokenizer, Post-Processor je Modell → Liste der zwingend nötigen Komponenten | B2, B3, ADR-003 |
| 1.2 | ADR-001 (Paketname), ADR-002 (Determinismus), ADR-005 (Fehler) | B1, B5, B9 |
| 1.3 | Verzeichnisstruktur, `doc.go` je Paket, README-Tabelle angepasst | LP-6 |
| 1.4 | CI: Matrix-Build inkl. 386, `test -race`, vet, staticcheck, gofmt, Fuzz (kurz), Benchmarks mit benchstat (Warnung), Abdeckungsbericht | NFA-003, 014, 021, 022, 030, 033 |
| 1.5 | Paket `vec`: Dot, Cosine, Norm, Normalize, Mean, WeightedMean, Centroid, Medoid, Distance; f32↔f64 mit Zielpuffer; int8 pro Vektor | ENC-070–072 |
| 1.6 | `internal/kernels`: Dot mit mehreren Akkumulatoren, blockierte MatMul, Parallelisierung über Ausgabeblöcke; **Spike**: GFLOP/s auf M1 messen | ENC-025, B4 |
| 1.7 | `scripts/reference/`: Python-Skript mit fixierten Versionen (`tokenizers`, `transformers`, `sentence-transformers`, `torch`), erzeugt Tokenizer- und Embedding-Referenzen; Format festlegen (ADR-006, z. B. JSON.gz für Tokens, float32-LE-Binärdatei.gz + JSON-Metadaten für Vektoren) | ENC-051, TOK-030 |
| 1.8 | Testkorpus Deutsch nach TOK-031 (alle genannten Fälle) plus Satzpaare für ENC-053 | TOK-031, ENC-053 |
| 1.9 | Mini-Testmodell (BERT, kleines Vokabular, 2 Schichten, d=32) mit Referenzwerten erzeugen und einchecken | ENC-052, B7 |
| 1.10 | `internal/fileformat`: Magic, Version, Länge, CRC/SHA-256, atomares Schreiben (temp + fsync + rename, Windows-Sonderfall) | IDX-041, ENC-012 |

Abnahme: CI grün; `vec` vollständig getestet; Spike-Zahlen und Vorschlag für D2/D3 liegen vor;
Referenzdaten für Mini-Modell eingecheckt.

**Stand v0.1 (2026-11-26):**

| # | Stand |
|---|---|
| 1.1 | erledigt (ADR-003) |
| 1.2 | erledigt: ADR-001, 002, 005 |
| 1.3 | erledigt: Pakete mit `doc.go`, CLI-Gerüst `gopher-embed version` |
| 1.4 | Workflow `.github/workflows/ci.yml` geschrieben, auf GitHub noch nicht gelaufen |
| 1.5 | erledigt: `vec`, Abdeckung 99 % |
| 1.6 | erledigt: `internal/kernels`, Messung in ADR-008 |
| 1.7 | erledigt: Tokenizer- und Embedding-Referenzen für beide Kandidaten erzeugt, reproduzierbar, Go-Lader in `internal/testcorpus` (ADR-006) |
| 1.8 | erledigt: `testdata/de/corpus.jsonl` (47 Fälle), `similarity.jsonl` (16 Tripel) |
| 1.9 | erledigt: `testdata/tinymodel` (BERT, 2 Schichten, d=32, float16, 74 KB) mit WordPiece- und Unigram-Tokenizer |
| 1.10 | erledigt: `internal/fileformat` (ADR-007), Fuzz-Test |

### v0.2 – Tokenizer

Ziel: exakte Übereinstimmung mit `tokenizers` für alle Kandidatenmodelle.

| # | Arbeitspaket | IDs |
|---|---|---|
| 2.1 | `internal/unicodedata` mit Generator (NFC/NFD/NFKC/NFKD, Kategorien) | TOK-011, B6 |
| 2.2 | JSON-Lader für `tokenizer.json`; unbekannte Komponenten → Fehler mit Namen | TOK-001 |
| 2.3 | Normalizer: NFC/NFD/NFKC, Lowercase, StripAccents, BertNormalizer, Replace, Prepend, Sequence, **Precompiled** | TOK-011, B3 |
| 2.4 | Pre-Tokenizer: BertPreTokenizer, Whitespace, WhitespaceSplit, Punctuation, Metaspace, Sequence | TOK-012 |
| 2.5 | Modell **Unigram** (Viterbi) zuerst, dann WordPiece | TOK-013, B2 |
| 2.6 | Post-Processor: TemplateProcessing, BertProcessing, RobertaProcessing; Token-Typ-IDs | TOK-015 |
| 2.7 | Ausgabe mit Byte-/Rune-Offsets, Truncation, Satzpaare (`longest_first`), Batch mit Padding, `Count`, `Decode` | TOK-020–025 |
| 2.8 | Ungültiges UTF-8: Verhalten wie Referenz, dokumentiert | TOK-032 |
| 2.9 | Referenztests für alle Kandidaten (Tokenizer-Dateien sind klein genug für `testdata/`, Lizenz prüfen) | TOK-030 |
| 2.10 | Fuzz (Laden, Kodieren), Race-Test parallel, Benchmark 20 µs/0 Allokationen | TOK-033, 040, 041 |
| 2.11 | SOLL: `vocab.txt` / `sentencepiece.bpe.model`-Lader; BPE | TOK-002, TOK-014 |

Abnahme: IDs und Offsets exakt gleich für 100 % des Korpus bei allen Kandidatenmodellen.
**Stand v0.2 (2026-11-26):**

| # | Stand |
|---|---|
| 2.1 | erledigt: Generator, Unicode 16.0, Graphem- und Normalisierungs-Konformanztests vollständig grün (ADR-004) |
| 2.2 | erledigt: Lader mit klaren Fehlern für nicht unterstützte Bestandteile |
| 2.3 | erledigt, inklusive `Precompiled` (TOK-011 erweitert, B3) |
| 2.4 | erledigt |
| 2.5 | erledigt: Unigram und WordPiece |
| 2.6 | erledigt (RobertaProcessing ohne `trim_offsets`) |
| 2.7 | erledigt: Offsets, Kürzen, Paare, Padding, `Count`, `Decode` |
| 2.8 | erledigt (ADR-011) |
| 2.9 | erledigt: beide Kandidaten, Mini-Tokenizer und 5 synthetische Tokenizer stimmen exakt; CI-Job `reference` lädt die Dateien |
| 2.10 | erledigt: Fuzz, Race, Benchmark. Kurzer Satz ≈ 14 µs (Ziel 20 µs erreicht); Allokationen 139 → 76 (v0.6.1, ADR-016), übrig bleiben die proportional zur Ausgabe |
| 2.11 | erledigt (v0.6.1, ADR-015): `vocab.txt`- und `sentencepiece.bpe.model`-Lader (`tokenize.LoadDir`), BPE mit ByteLevel; exakt gleich wie transformers/tokenizers, auch für das echte e5-SentencePiece-Modell und GPT-2 |

Hinweis: Ungültiges UTF-8 wird wie in Python pro Byte durch U+FFFD ersetzt, nicht wie bei
`strings.ToValidUTF8` (ADR-006).
Risiko: Offsets nach `Precompiled`-Normalisierung (Ausrichtung Original ↔ normalisiert) sind fehleranfällig;
früh testen.

### v0.3 – Encoder float32 und Gesamt-API

Ziel: ein Kandidatenmodell liefert Embeddings mit Kosinus ≥ 0,9999 zur Referenz. urbs42 kann starten.

| # | Arbeitspaket | IDs |
|---|---|---|
| 3.1 | `internal/safetensors`: Header-Parser, f32/f16/bf16 → f32, Fuzz | ENC-010 |
| 3.2 | `config.json`-Lader mit Validierung (Aktivierungen gelu/gelu_new/relu, eps, …) | ENC-003 |
| 3.3 | Tensor-Validierung: fehlend/überzählig mit Namen, Formen, NaN/Inf | ENC-011 |
| 3.4 | BERT-Vorwärtsrechnung (Embeddings, LayerNorm, MHA mit Maske, FFN, Residual) | ENC-001, ENC-020 |
| 3.5 | Pooling (Mean, CLS, aus `1_Pooling/config.json`), L2-Normierung | ENC-021, 022 |
| 3.6 | Batch mit Längensortierung, Reihenfolge erhalten; `context.Context` zwischen Schichten; Test einzeln = im Stapel | ENC-020, 023, 026 |
| 3.7 | Lange Texte: Kürzen oder überlappende Abschnitte (einzeln / gemittelt) | ENC-027 |
| 3.8 | XLM-R-Architektur (Positions-IDs ab `padding_idx+1`) | ENC-002 |
| 3.9 | Manifest-Format, Prüfsummen, Rollen/Präfixe; `embed.Load`, `Embed`, `EmbedOne`, `Embedder`-Interface, `ModelID`, `slog` | API-001–005, 010–013, ENC-030 |
| 3.10 | CLI-Grundgerüst (`flag`), `fetch` (net/http, Revision fixiert, erzeugt Manifest), `embed` (JSON-Zeilen) | API-020, 022, LP-7 |
| 3.11 | Referenztests ENC-050 in CI mit gecachten Modellen; ENC-053-Plausibilitätstest | ENC-050, 053, NFA-031 |
| 3.12 | Leitfaden „Modell vorbereiten“ | NFA-041 |

Abnahme: Kosinus ≥ 0,9999 und max. Abweichung < 1e-4 für mindestens ein Kandidatenmodell;
`GOMAXPROCS=1` vs. `N` bit-identisch.

**Stand v0.3 (2026-11-26):**

| # | Stand |
|---|---|
| 3.1 | erledigt: `internal/safetensors` (F32/F16/BF16/F64), Fuzz-Test |
| 3.2 | erledigt |
| 3.3 | erledigt: fehlende, überzählige, falsch geformte Tensoren mit Namen; NaN/Inf; Präfixe `bert.`/`roberta.` |
| 3.4 | erledigt, ohne Padding (ADR-012) |
| 3.5 | erledigt: mean, cls, max, mean_sqrt_len, Normalize |
| 3.6 | erledigt: einzeln = Stapel bit-identisch, Worker-Zahl egal, Abbruch zwischen Schichten |
| 3.7 | erledigt: Kürzen oder überlappende Fenster (`embed.LongText`, `EmbedChunks`) |
| 3.8 | erledigt, geprüft mit Mini-XLM-R (BF16, CLS, Normalize, gelu_new) |
| 3.9 | erledigt: `embed.Load`, `Embed`, `EmbedOne`, `Embedder`, Manifest mit SHA-256, Rollen und Präfixe, `slog` |
| 3.10 | erledigt: `fetch` (echt gegen Hugging Face getestet), `embed`, zusätzlich `manifest` |
| 3.11 | erledigt: e5 max. Abweichung 2,5·10⁻⁷, paraphrase 6,3·10⁻⁷; ENC-053 16/16 für beide; CI-Job `reference` lädt die Modelle |
| 3.12 | erledigt (v0.6.1): Leitfaden [`guide-model.md`](guide-model.md) |

Gemessen (M1, e5-small, ein kurzer Satz mit 11 Tokens): 43 ms auf einem Kern, 17 ms auf allen Kernen;
Stapel: 24 Sätze/s auf einem Kern, 58 Sätze/s auf allen. Optimierung folgt in v0.4.

### v0.4 – Schnell

| # | Arbeitspaket | IDs |
|---|---|---|
| 4.1 | int8: lineare Schichten (Skala pro Ausgabekanal), dynamische Aktivierungsquantisierung pro Zeile, int32-Akkumulation | ENC-040 |
| 4.2 | int8-Embedding-Tabelle | ENC-041 |
| 4.3 | Binärformat für quantisierte Modelle (über `internal/fileformat`) | ENC-012 |
| 4.4 | CLI `quantize` mit Qualitätsbericht (Mittel ≥ 0,99, Minimum ≥ 0,97, Recall@10 Δ ≤ 2 pp) | ENC-042, 043, API-021 |
| 4.5 | Kernel-Optimierung in reinem Go (D3 entschieden): Parallelisierung über Zeilen und Spalten, Durchsatz auf vielen Kernen (Mac Studio / Mac mini) | ENC-025 |
| 4.6 | Allokationsfreie Wiederverwendung (Arbeitspuffer-Pool pro Encoder) | NFA-013 |
| 4.7 | CLI `bench`; Leistungsziele messen und in `docs/performance.md` + NFA festschreiben | API-024, NFA-010–012 |
| 4.8 | Modellvergleich auf ENC-053, Entscheidung D4 (ADR-009) | OFE-01 |
| 4.9 | SOLL: Memory-Mapping (`syscall.Mmap` unter Unix, Rückfall auf Lesen; Windows/386 Rückfall) | ENC-013 |

Abnahme: int8-Qualitätsgrenzen erfüllt; Speicher int8-Small < 200 MB; Leistungswerte festgeschrieben.

**Stand v0.4 (2026-11-27):**

| # | Stand |
|---|---|
| 4.1 | erledigt, als Gewichtsquantisierung (ADR-013, ENC-040 angepasst) |
| 4.2 | erledigt: Embedding-Tabelle int8 mit Skala pro Token |
| 4.3 | erledigt: `model.gemb` (ADR-007/013), deterministisch, Prüfsumme |
| 4.4 | erledigt: `gopher-embed quantize` mit Bericht; e5 mittlerer Kosinus 0,99987, min. 0,99906, Recall@10-Verlust 1,3 pp |
| 4.5 | erledigt in reinem Go (D3): Aufteilung nach Zeilen und Spalten, zeilenweise Schritte parallel; Durchsatz 58 → 122 Sätze/s |
| 4.6 | erledigt (v0.6.1, ADR-016): Arbeitsspeicher pro Encoder wiederverwendet; im eingeschwungenen Zustand nur Ergebnis + konstanter Anteil (32er-Stapel 9,2 MB → 0,6 MB pro Aufruf); Indexsuche unabhängig von der Indexgröße; beides per Test gesichert |
| 4.7 | erledigt: `gopher-embed bench`, Ziele festgeschrieben (`docs/performance.md`) |
| 4.8 | erledigt: Standardmodell `multilingual-e5-small` (OFE-01 [E], ADR-009), `gopher-embed fetch` ohne Argument lädt es |
| 4.9 | erledigt (v0.6.1, ADR-016): `model.gemb` wird unter macOS/Linux/BSD eingeblendet, sonst gelesen; Tensoren sind Sichten statt Kopien. e5 int8 lädt in 29 statt 70–93 ms, Go-Heap 1 statt 114 MB |


### v0.5 – Index

| # | Arbeitspaket | IDs |
|---|---|---|
| 5.1 | Datenmodell: Einträge, typisierte Metadaten, Namespaces, Modellkennung + Dimension | IDX-001–005 |
| 5.2 | CRUD, Iteration, Namespace löschen/kopieren/umbenennen | IDX-010, 014 |
| 5.3 | Exakte Suche, Top-k mit Heap, Mindestähnlichkeit, Multi-Namespace, Stapelsuche parallel | IDX-011, 013, 020 |
| 5.4 | Filter-AST (=, ≠, <, ≤, >, ≥, in, Tag, und/oder/nicht), während der Suche ausgewertet | IDX-012 |
| 5.5 | Nebenläufigkeit: RWMutex pro Namespace oder Copy-on-Write-Segmente; Race-Tests | IDX-015 |
| 5.6 | float32/int8-Speicherung mit optionaler f32-Nachbewertung; Löschmarken + Verdichtung | IDX-030, 031 |
| 5.7 | Persistenz: Datei pro Index und Verzeichnis pro Namespace, deterministisch, atomar, Prüfsumme, Fuzz | IDX-040–042, 044, D5 |
| 5.8 | Neuaufbau aus (ID, Text, Metadaten) + Embedder, Fortschritt, Abbruch | IDX-043 |
| 5.9 | CLI `search`, `inspect`; Leitfaden „Index verwenden“ | API-023, 026, NFA-041 |
| 5.10 | Benchmark 10.000 × 384 < 1 ms, Laden 100.000 < 200 ms | IDX-050 |

**Stand v0.5 (2026-11-27):**

| # | Stand |
|---|---|
| 5.1 | erledigt: sechs Metadatentypen, Namespaces, Modellkennung und Dimension (ADR-014) |
| 5.2 | erledigt: Upsert, Delete, Get, Len, Range, Namespaces löschen/kopieren/umbenennen |
| 5.3 | erledigt: exakte Suche mit fester Reihenfolge, Mindestähnlichkeit, mehrere Namespaces, Stapelsuche parallel |
| 5.4 | erledigt: Filterausdrücke während der Suche |
| 5.5 | erledigt: RWMutex, Race-Test mit gleichzeitigem Lesen und Schreiben |
| 5.6 | erledigt: int8 mit optionaler float32-Nachbewertung (Recall@10 0,93 bzw. 1,0 auf Zufallsdaten), Löschmarken, Verdichtung |
| 5.7 | erledigt: Datei und Verzeichnis (nur Geändertes), atomar, deterministisch, Fuzz-Test |
| 5.8 | erledigt: `index.Rebuild` mit Fortschritt und Abbruch; `embed.Model` ist `index.Encoder` |
| 5.9 | erledigt: CLI `index`, `search`, `inspect` |
| 5.10 | erledigt: Suche 10.000 × 384 in 0,38 ms, Laden 100.000 in 196 ms (float32) / 126 ms (int8) |

OFE-05 entschieden [E]: Standard ist das Verzeichnis mit einer Datei pro Namespace (`SaveDir`, CLI `index` ohne Flag); eine Datei (`Save`, CLI `-file`) bleibt wählbar.

Hinweis: v0.5 hängt nur von `vec` und `internal/fileformat` ab und kann **parallel zu v0.2–v0.4**
entwickelt werden (Testvektoren zufällig mit Seed).

### v0.6 – Auswahl (`pick`)

| # | Arbeitspaket | IDs |
|---|---|---|
| 6.1 | Kandidatentyp unabhängig vom Index; Scoring rel/akt/wicht mit Gewichten, Min-Max oder feste Skala, Metadatennamen konfigurierbar, Erklärung | SEL-001–005, 040 |
| 6.2 | MMR (λ), Beinahe-Duplikate (Schwelle, wichtiger/neuer bleibt) | SEL-010, 011 |
| 6.3 | Budget mit `func(string) int`, mehrere Töpfe mit Weitergabe von Restbudget, Sortierung | SEL-020–022 |
| 6.4 | Semantischer Cache: Schlüsselmetadaten, Schwelle, LRU, Alter in Simulationszeit, Kennzahlen | SEL-030–033 |
| 6.5 | Determinismus: Gleichstand → ID; Leitfaden „Abruf für LLM-Prompts“ | SEL-041, NFA-041 |

**Stand v0.6 (2026-11-27):**

| # | Stand |
|---|---|
| 6.1 | erledigt: `pick.Candidate` unabhängig vom Index, `Scorer` mit Gewichten, Halbwertszeit, MinMax oder feste Skala, Felder per Name, Erklärung je Eintrag |
| 6.2 | erledigt: `MMR`, `RemoveDuplicates` mit Regel (Score, wichtiger, neuer) |
| 6.3 | erledigt: `Fill` mit Töpfen, Weitergabe von Restbudget, Ausgabe nach Score oder chronologisch |
| 6.4 | erledigt: `Cache` mit Bereich (`Scope`), Schwelle, LRU, Alter in Simulationszeit, Trefferquote und Einsparung |
| 6.5 | erledigt: Gleichstand nach ID; Leitfaden `docs/guide-retrieval.md` |

Kette aus Bewertung, Duplikaten, MMR und Budget für 200 Kandidaten mit 384 Dimensionen: 4,8 ms (M1, ein Aufruf).

Ebenfalls parallelisierbar (hängt nur von `vec` ab).

### v0.7 – Namen und Muster (`match`)

| # | Arbeitspaket | IDs |
|---|---|---|
| 7.1 | Gazetteer + Aho-Corasick über normalisierten Text, Offset-Rückabbildung auf Original (Byte/Rune) | MAT-001, 002 |
| 7.2 | Deutsche Normalisierung (Groß/klein, ä/ae, ß/ss, Bindestriche/Leerzeichen), Wortgrenzen | MAT-003, 004 |
| 7.3 | Beugung (Genitiv-s, Apostroph, konfigurierbare Endungen), Überlappungsauflösung, Mehrdeutigkeit | MAT-005–007 |
| 7.4 | Laufzeit-Änderungen: unveränderlicher Automat + atomarer Austausch (`atomic.Pointer`) | MAT-008 |
| 7.5 | Muster: Telefon (konfigurierbar), Geld (Cent), Uhrzeit (Minuten, alle Lesarten), Datum relativ zu Bezugsdatum, Zahlen/Zahlwörter; eigene Muster | MAT-020–022 |
| 7.6 | SOLL: Damerau-Levenshtein mit Längenschwelle, markierte Fuzzy-Treffer; KANN: Kölner Phonetik | MAT-010–012 |
| 7.7 | Korpus, Fuzz, Benchmark < 10 µs | MAT-031, 032 |

Unabhängig von allen anderen Paketen, kann jederzeit parallel laufen.

**Stand v0.10 (2026-11-28, in Arbeit):**

| # | Stand |
|---|---|
| 10.1 | erledigt: DeBERTa-v2-Architektur im Encoder (entflochtene Aufmerksamkeit c2p/p2c, logarithmische Positions-Buckets, Pooler und Klassifikator), `Model.Classify`, `Labels`, `Softmax` (ADR-019). mDeBERTa-v3 (D8) reproduziert die Logits von transformers auf den PAWS-X-Paaren innerhalb 1e-4; der Tokenizer brauchte keine Ergänzung |
| 10.2 | offen: Klassifikationskopf für BERT/XLM-R und `rerank` mit Referenz gegen `CrossEncoder` (RNK-001–003) |
| 10.3 | offen: Paket `nli` mit Prämisse/Hypothese und Wahrscheinlichkeiten (RNK-010–013) auf Basis von `Classify` |

**Stand v0.9 (2026-11-27):**

| # | Stand |
|---|---|
| 9.1 | erledigt: HNSW (M, EfConstruction, EfSearch, Seed), sequenzieller Aufbau mit PCG-Seed (ADR-010) |
| 9.2 | erledigt: automatischer Wechsel ab 5.000 Einträgen je Namespace, API unverändert |
| 9.3 | erledigt: Recall@10 = 1.000 auf geclusterten 100.000 × 384, Suche 0,58 ms mit EfSearch 24 (IDX-050 erreicht, ADR-010) |
| 9.4 | erledigt: Graph wird mit Format v2 gespeichert, Filter und Löschmarken in der Suche; Abweichung von IDX-042 für Namespaces mit Graph (ADR-010) |
| 9.5 | erledigt: `LoadOptions.Map`, Spalten-Blöcke ausgerichtet, Kopie bei Änderungen |

**Stand v0.8 (2026-11-27):**

| # | Stand |
|---|---|
| 8.1 | erledigt: `Splitter` für Deutsch und Englisch mit Byte- und Rune-Offsets; Abkürzungen (erweiterbar), Initialen, Ordinalzahlen, Dezimalzahlen, Ellipsen, wörtliche Rede; Zeilenumbruch trennt (ADR-018). Englisch als zweite Sprache, also SUM-003 erfüllt |
| 8.2 | erledigt: `Group` mit `Single` (Schwellenwert) und `Average` (Abbruch nach Schwelle oder Gruppenanzahl), deterministisch |
| 8.3 | erledigt: `Cluster` mit Mitgliedern, Zentroid, Medoid und innerer Ähnlichkeit |
| 8.4 | erledigt: `Summarize` mit TextRank, Gewichten, Anzahl- und Token-Budget, MMR (`Diverse`), Originalreihenfolge |
| 8.5 | erledigt: `examples/` mit eigenem `go.mod`: `cluster` (k-means), `drift` (ADWIN), `classify` (Klassifikator, `engine.Run`); CI baut und prüft sie |
| 8.6 | nicht erledigt (KANN): Themenwörter mit TF-IDF |

**Stand v0.7 (2026-11-27):**

| # | Stand |
|---|---|
| 7.1 | erledigt: `Gazetteer` mit Einträgen (Kennung, Typ, Hauptform, Varianten), Aho-Corasick über die Bytes des gefalteten Texts, Byte- und Rune-Offsets ins Original (ADR-017) |
| 7.2 | erledigt: Groß/klein, ä/ae, ö/oe, ü/ue, ß/ss, weitere Akzente (é/e, auch zerlegt geschrieben), Bindestriche und Leerzeichen; Wortgrenzen |
| 7.3 | erledigt: Endungen aus der Sprachtabelle („Leas“, „Lea's“, „Jonas'“); Typen in `Declined` werden wie Ortsnamen gebeugt („zum Goldenen Hirschen“); längster Treffer, dann exakt, dann ungebeugt, dann `TypeOrder`; alle Kandidaten bei Mehrdeutigkeit |
| 7.4 | erledigt: unveränderlicher Stand hinter `atomic.Pointer`, Änderungen bauen neu und tauschen aus |
| 7.5 | erledigt: `Extractor` mit Telefon (Format austauschbar, auch per regulärem Ausdruck), Geld in Cent mit Zahlwörtern, Uhrzeit mit allen Lesarten, Datum relativ zum Bezugsdatum, Zahlen; eigene Muster; Deutsch und Englisch als Sprachtabellen (OFE-08) |
| 7.6 | erledigt: Damerau-Levenshtein mit Längenschwelle (einstellbar), Abstand im Treffer; Kölner Phonetik (`ColognePhonetic`, Option `Phonetic`) |
| 7.7 | erledigt: Korpus `testdata/match` (28 Sätze), Fuzz-Tests, Abgleich der unscharfen Suche mit Brute Force; 1.000 Einträge, 30 Wörter: 7,3 µs (M1) |

### v0.8 – Verdichten (`summarize`)

| # | Arbeitspaket | IDs |
|---|---|---|
| 8.1 | Satzzerlegung Deutsch mit Offsets; Abkürzungen (erweiterbar), Ordinalzahlen, Datum, Uhrzeit, Dezimal, Ellipsen, wörtliche Rede; SOLL Englisch | SUM-001–003, D7 |
| 8.2 | Schwellenbasierte Gruppierung (deterministisch), SOLL Average-Linkage | SUM-010, 011 |
| 8.3 | Pro Gruppe: Mitglieder, Zentroid, Medoid, innere Ähnlichkeit | SUM-012 |
| 8.4 | TextRank auf Ähnlichkeitsgraph, Begrenzung nach Anzahl/Budget, Originalreihenfolge, SOLL Gewichtung und MMR | SUM-020–024 |
| 8.5 | `examples/`: classify, kmeans, drift mit gopher-learn (eigenes `go.mod` im Beispielordner, damit das Hauptmodul abhängigkeitsfrei bleibt) | SUM-013, API-031, RNK-020 |
| 8.6 | KANN: Themenwörter (TF-IDF, Stoppwörter) | SUM-030 |

Hinweis: Beispiele mit gopher-learn brauchen ein **separates Modul** (`examples/go.mod`), sonst landet
gopher-learn in `require` des Hauptmoduls (Konflikt mit NFA-001/API-030).

### v0.9 – Groß

| # | Arbeitspaket | IDs |
|---|---|---|
| 9.1 | HNSW (M, efConstruction, efSearch, Seed), deterministischer Aufbau (sequenzielles Einfügen oder feste Reihenfolge) | IDX-021, ADR-010 |
| 9.2 | Automatischer Wechsel ab Schwelle (Standard 5.000), API transparent | IDX-020, 023 |
| 9.3 | Recall@10 ≥ 0,95 bei 100.000 × 384, Suche < 1 ms | IDX-022, 050 |
| 9.4 | HNSW mit Filtern während der Suche, Löschmarken, Verdichtung, Persistenz des Graphen | IDX-012, 031, 040 |
| 9.5 | Memory-Mapping für den Index (das Modell ist seit v0.6.1 eingeblendet, ADR-016) | ENC-013 |

### v0.10 – Genauer (`rerank`, `nli`)

Nach Entscheidung D8 (mDeBERTa-v3, DeBERTa-v2-Architektur, ADR-019). Klassifikationskopf auf DeBERTa-v2 und BERT/XLM-R, Satzpaare (TOK-022), Referenztests gegen
`CrossEncoder` (RNK-001–003), NLI-Wahrscheinlichkeiten (RNK-010–013).

### v1.0 – Stabile API

API-Review aller Pakete, Formatversionen eingefroren (NFA-043), Leitfäden vollständig (NFA-040/041),
Leistungstabelle im README, Abdeckung ≥ 85 %, keine offenen MUSS-Anforderungen.

---

## 5. Parallele Arbeitsstränge

```
v0.1 Fundament ──┬── v0.2 Tokenizer ── v0.3 Encoder f32 ── v0.4 Schnell ──┐
                 ├── v0.5 Index ──────────────────────────────────────────┼── v0.9 HNSW
                 ├── v0.6 pick ───────────────────────────────────────────┤
                 ├── v0.7 match ──────────────────────────────────────────┤
                 └── v0.8 summarize (Satzzerlegung sofort; TextRank mit vec)┴── v0.10 ── v1.0
```

Der kritische Pfad ist Tokenizer → Encoder → int8. Index, Auswahl, Namenserkennung und Satzzerlegung
hängen nur von `vec` ab und können von Beginn an parallel entstehen. Versionsnummern bleiben in
Roadmap-Reihenfolge; parallel fertige Pakete werden mit dem nächsten Tag veröffentlicht.

---

## 6. Teststrategie und Testdaten

| Ebene | Inhalt | Ort |
|---|---|---|
| Unit | jede Pipeline-Stufe, jeder Kernel, jeder Filter | `*_test.go` |
| Referenz | Tokenizer exakt, Encoder mit Toleranz | `testdata/reference/`, CI mit Modell-Cache |
| Mini-Modell | vollständiger Encoder-Pfad ohne Download | `testdata/tinymodel/` |
| Eigenschaften | einzeln = Stapel, `GOMAXPROCS` 1 = N, Speichern→Laden = Identität, deterministische Datei | Tests pro Paket |
| Fuzz | alle Lader/Parser, Kodieren, Muster | `Fuzz…` |
| Race | Tokenizer, Encoder, Index, Gazetteer, Cache | `go test -race` |
| Benchmark | alle Hot Paths, Vergleich mit Hauptzweig | `Benchmark…`, benchstat |
| Plausibilität Deutsch | ENC-053-Satzpaare je Modell | `testdata/de/` |

Referenzdaten: Python läuft nur lokal einmalig (`scripts/reference/`, `requirements.txt` mit fixen
Versionen, Skript schreibt Versionen in die Ausgabe). Große Modelle werden nie eingecheckt (`.gitignore`
deckt `/models/` ab); Tokenizer-Dateien nur, wenn ihre Lizenz es erlaubt (sonst ebenfalls im CI-Cache).

---

## 7. Risiken

| Risiko | Wirkung | Gegenmaßnahme |
|---|---|---|
| Leistungsziele unerreichbar (B4) | Enttäuschte Erwartung bei urbs42 | Spike in v0.1, Ziele neu festlegen, Assembler (D3), Batching/Cache im Abnehmer |
| Tokenizer-Randfälle (Precompiled, Offsets, Unicode-Version) | Unbemerkt schlechtere Embeddings | Referenztests mit großem, gezielt gemeinem Korpus; Unicode-Version fixieren |
| Speicher > 200 MB bei 250k-Vokabular | NFA-012 verfehlt | int8-Embedding-Tabelle (ENC-041), Memory-Mapping |
| Determinismus über Architekturen | Unterschiedliche Indizes je Plattform | Toleranzbasierte Tests, Doku in ADR-002; Modellkennung schließt Quantisierung ein |
| Instabile Benchmark-CI | Falsche Alarme | benchstat mit Signifikanz, erst Warnung |
| Modell-Lizenzen | Rechtliche Unklarheit | Lizenz im Manifest (API-011), keine Verteilung von Gewichten |
| Hugging-Face-Downloads in der CI | Flakiness, Rate-Limits | Cache mit fixer Revision als Schlüssel |

---

## 8. Nächste konkrete Schritte

1. D9 bestätigen (GitHub Actions). D1 ist entschieden (`pick`).
2. Arbeitspaket 1.1: Kandidatenmodelle prüfen, ADR-003 schreiben (bestätigt oder widerlegt B2/B3).
3. Gerüst (1.3) und CI (1.4) anlegen, damit jeder weitere Schritt sofort geprüft wird.
4. `vec` (1.5) und Kernel-Spike (1.6) – Spike-Ergebnis an Auftraggeber für D2/D3.
5. Referenzskript, Testkorpus, Mini-Modell (1.7–1.9).
6. Danach v0.2 (Unigram zuerst) und parallel v0.5 (Index) beginnen.
