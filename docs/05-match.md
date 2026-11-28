# 05 – Name and pattern recognition (`match`)

Much information in texts can be found without a neural network: known names, places, phone numbers,
amounts, times. The package is rule-based, fast and needs no model.

## Gazetteer

**MAT-001 MUST [V]** Directory of known entries: identifier, type (free to choose, e.g. `person`, `place`
(place), `business` (business)), main form, variants (nicknames, abbreviations, first and last name separately).

**MAT-002 MUST [V]** Find all occurrences in a text in one pass (Aho-Corasick), with byte and rune offsets,
type and identifier.

**MAT-003 MUST [V]** Word boundaries are respected ("Lea" does not match "Leander").

**MAT-004 MUST [V]** Normalization for German: case, ä/ae, ö/oe, ü/ue, ß/ss, hyphens and spaces in names.

**MAT-005 MUST [V]** Simple German inflection: genitive s and apostrophe ("Leas", "Jonas'"), endings for place
names ("im Café Krone"). Configurable list of endings.

*Implemented in v0.7 (ADR-017):* the endings come from the language table (German: "s", "'s", "'"; the bare
apostrophe only after s, x, z). Types in `GazetteerOptions.Declined` are inflected like place names: the last
word takes "s", "es", "n", "en", the others swap the adjective endings ("Goldener Hirsch" → "zum Goldenen
Hirschen"). For persons this is switched off, so that "Leon" is not read as "Leo" with an ending.

**MAT-006 MUST [V]** Overlapping matches are resolved: the longest match wins; on a tie, the more specific type
(order configurable).

*Implemented in v0.7:* order of the rules: longer, then exact before fuzzy before phonetic, then without before
with an ending, then type by `TypeOrder`, then earlier in the text.

**MAT-007 MUST [V]** Ambiguous matches (two persons named "Jonas") are reported with all candidates; the caller
decides.

**MAT-008 MUST [V]** Entries can be added and removed at run time; the automaton is rebuilt incrementally or
when needed, and reading remains possible meanwhile.

## Fuzzy search

**MAT-010 SHOULD [V]** Typo-tolerant search (Damerau-Levenshtein) with a length-dependent threshold
(e.g. 0 errors up to 4 characters, 1 error up to 8, otherwise 2).

*Implemented in v0.7:* the threshold can be changed via `GazetteerOptions.MaxDistance`. Cost: 1,000 entries,
30 words, about 95 µs (M1); therefore it can be switched off and is off by default.

**MAT-011 SHOULD [V]** Fuzzy matches are marked as such and reported with their distance.

**MAT-012 MAY [V]** Phonetic matching for German (Kölner Phonetik).

## Patterns

**MAT-020 MUST [V]** Built-in patterns with a normalized value:
- Phone numbers (German notations, format configurable so that a game world can have its own formats)
- Amounts of money ("12,50 €", "zwölf Euro" as MAY), value in cents
- Times ("halb acht" (half past seven), "19:30", "um sieben" (at seven)), value as minutes since midnight
- Dates and relative expressions ("morgen" (tomorrow), "nächsten Freitag" (next Friday)), resolved against a
  passed reference date
- Numbers in digits and simple number words

**MAT-021 MUST [V]** Custom patterns can be registered (regular expression + conversion function).

**MAT-022 MUST [V]** Ambiguous times ("um sieben", at seven) are reported with all readings.

*Implemented in v0.7:* two readings (morning and evening) exist for spoken times up to 12 o'clock without a
time-of-day word ("um sieben", "halb acht"), and in German "um 7" without "Uhr". Digits with "Uhr" or a colon
count as 24-hour times in German, but not in English. "abends" (in the evening), "nachts" (at night) and "pm"
fix the reading.

## General

**MAT-030 MUST [V]** No model and no embeddings needed (LP-6).

**MAT-031 MUST [V]** Test corpus with German sentences and expected matches; fuzz tests.

**MAT-032 SHOULD [V]** Target: 1,000 entries in the directory, a sentence of 30 words, under 10 µs (Apple M1).
