# Guide: names and values in text

Package `match` finds known names (persons, places, businesses) and values (times, dates, amounts,
phone numbers, numbers) in text. It needs no model and works in microseconds, so it can run on every
line of a conversation. This guide shows how urbs42-style code uses it. Design details are in
[ADR-017](adr/017-name-and-pattern-matching.md).

## 1. Build a gazetteer

```go
g, err := match.NewGazetteer(match.GazetteerOptions{
	TypeOrder: []string{"person", "business", "place"}, // most specific first
	Declined:  []string{"business", "place"},            // decline like German place names
})
err = g.Add(
	match.Entry{ID: "lea", Type: "person", Name: "Lea Brandt", Variants: []string{"Lea", "Brandt"}},
	match.Entry{ID: "jonas-w", Type: "person", Name: "Jonas Weber", Variants: []string{"Jonas", "Weber"}},
	match.Entry{ID: "jonas-m", Type: "person", Name: "Jonas Müller", Variants: []string{"Jonas"}},
	match.Entry{ID: "hirsch", Type: "place", Name: "Goldener Hirsch"},
)
```

- `ID` is yours, for example the character ID. Adding an entry with an existing ID replaces it.
- `Type` is free text. `TypeOrder` decides between overlapping matches of the same length and orders
  candidates.
- `Variants` are all other forms people use: first name, last name, nickname, abbreviation. Nothing
  is derived automatically, because "Weber" alone may mean someone else in your world.
- Add many entries in one call: every change rebuilds the automaton (5 ms for 1,000 entries).
  `Find` keeps working during a rebuild.

## 2. Find names

```go
for _, m := range g.Find("Leas Bruder trifft Jonas' Freundin zum Goldenen Hirschen.") {
	fmt.Println(m.Text, m.Start, m.End, m.Candidates)
}
// Leas 0 4 [{lea person Lea}]
// Jonas' 19 25 [{jonas-m person Jonas} {jonas-w person Jonas}]
// Goldenen Hirschen 39 56 [{hirsch place Goldener Hirsch}]
```

What matches:

| Text | Finds | Why |
| --- | --- | --- |
| `MUELLER`, `Mueller`, `Müller` | Müller | case and umlaut spelling are folded |
| `Hans Peter`, `Hans-Peter` | Hans-Peter | hyphens and spaces are the same |
| `Leas`, `Lea's`, `Jonas'` | Lea, Jonas | genitive endings |
| `zum Goldenen Hirschen` | Goldener Hirsch | type `place` is declined |
| `Leander` | nothing | matches end at word boundaries |

**Ambiguity.** "Jonas" above has two candidates. The library reports both and does not guess
(MAT-007). Resolve it with what you know: who is in the scene, who the speaker knows, who was
mentioned last. `m.Ambiguous()` tells you when you need to.

**Offsets.** `Start`/`End` are byte offsets, `RuneStart`/`RuneEnd` rune offsets into the original
text; `m.Text == text[m.Start:m.End]`.

## 3. Typing errors and sound-alikes

```go
g, _ := match.NewGazetteer(match.GazetteerOptions{Fuzzy: true, Phonetic: true})
```

With `Fuzzy`, names are found with up to one error in 5–8 letters and two in longer names ("Konard
Zimermann" finds "Konrad Zimmermann"); `MaxDistance` changes the limits. With `Phonetic`, names that
sound the same in German are found ("Mayer" for "Meier"). Both report `Distance > 0`, `Phonetic`
marks the second. Use them for text typed by players or produced by speech recognition, and treat
such matches as less certain. Fuzzy matching costs about 95 µs per sentence with 1,000 entries
instead of 7 µs.

## 4. Extract values

```go
e, err := match.NewExtractor(match.ExtractorOptions{})
now := world.Clock() // the simulation time, not time.Now()
for _, v := range e.Extract("Nächsten Freitag um halb acht, Tisch für 12,50 €.", now) {
	switch v.Kind {
	case match.KindDate:
		fmt.Println(v.Date) // 2026-12-04 if now is Friday, 27 November 2026
	case match.KindTime:
		fmt.Println(v.Minutes) // [450 1170]: 7:30 or 19:30
	case match.KindMoney:
		fmt.Println(v.Cents, v.Currency) // 1250 EUR
	}
}
```

| Kind | Examples | Value |
| --- | --- | --- |
| `KindPhone` | `030 1234567`, `+49 (0)171 123 45 67`, `(030) 98765-43` | `Phone`: `+49301234567` |
| `KindMoney` | `12,50 €`, `€5`, `12 Euro 50`, `3 Euro und 20 Cent`, `zwölf Euro fünfzig`, `1.234,- EUR` | `Cents`, `Currency`, `Number` |
| `KindTime` | `19:30`, `19.30 Uhr`, `um sieben`, `halb acht`, `zehn vor halb acht`, `Viertel nach sieben abends`, `Mitternacht` | `Minutes` since midnight, all readings |
| `KindDate` | `3.4.2026`, `3.4.`, `am 3. April`, `2026-04-03`, `morgen`, `nächsten Freitag`, `in drei Tagen`, `vor einer Woche` | `Date` at midnight |
| `KindNumber` | `42`, `1.234,5`, `zweiundvierzig` | `Number` |

**Reference time.** Relative dates and dates without a year are resolved against the time you pass.
Pass the simulation time so that results are reproducible (LP-4). With a zero time they are skipped.

**Two readings.** "um sieben" may be 7:00 or 19:00; `Minutes` holds both, ascending
(MAT-022). Words such as "abends" or "morgens" fix the reading. Pick the one that fits your
scene, for example the next one after the current time.

**Overlaps.** "12,50 €" is an amount, not the number 12,5: the longest value wins.

## 5. Your own world

A game world has its own currency, phone numbers and terms.

```go
de := match.German()
de.Currencies = append(de.Currencies, match.Currency{
	Code: "TAL", Words: []string{"Taler"}, MinorWords: []string{"Groschen"}, Minor: 12,
})
e, err := match.NewExtractor(match.ExtractorOptions{
	Language: de,
	Phone:    &match.PhoneFormat{Pattern: regexp.MustCompile(`\b42-\d{4}\b`)},
	Patterns: []match.Pattern{{
		Kind:   "room",
		Regexp: regexp.MustCompile(`Zimmer (\d+)`),
		Convert: func(g []string) (any, bool) {
			n, err := strconv.Atoi(g[1])
			return n, err == nil
		},
	}},
})
```

- `Language` is a table of words and rules. `German()` and `English()` return copies you can change:
  currencies, measures that stop "um 10 Prozent" from being read as a time, weekday names, and more.
- `PhoneFormat.Pattern` replaces the built-in phone recognizer.
- `Patterns` are regular expressions with a conversion function (MAT-021). They win over built-in
  kinds of the same length.
- `Kinds` limits the result, for example to times and dates.

## 6. English

```go
g, _ := match.NewGazetteer(match.GazetteerOptions{Language: match.English()})
e, _ := match.NewExtractor(match.ExtractorOptions{Language: match.English()})
```

English uses "'s" and "'" for names, 12-hour times ("7:30" has two readings unless "pm" follows),
month/day/year dates (set `DateOrder` to `"DMY"` for British texts), and number words such as
"twenty-two" or "one hundred and five". Use one extractor per language: some words differ in meaning
("am" is a German preposition and an English time marker).

## Limits

The recognizers are rules, tested on a German and English corpus (`testdata/match`) and fuzzed. They
miss unusual phrasings, and they read what they see: "um 3 verschoben" becomes a time. Check values
that trigger actions in your world, or limit `Kinds` to what you need.
