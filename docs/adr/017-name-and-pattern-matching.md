# ADR-017: Name and pattern matching

Status: accepted (2026-11-27)

## Context

v0.7 builds `match` from `docs/05-match.md`: a gazetteer of known names and
recognizers for phone numbers, amounts, times, dates and numbers, all
without a model (MAT-030). urbs42 uses it to learn facts from
conversations: who was mentioned, where, when. Names vary in German texts
(case, umlaut spelling, hyphens, inflection), and many characters share a
first name. OFE-08 decided German and English, with the language as an
exchangeable table.

## Decisions

- **Folding.** Text and names are folded to lower case, ä/ö/ü → ae/oe/ue,
  ß → ss, other Latin and Greek diacritics removed (é → e, also when
  written with a combining mark), apostrophes unified, and runs of white
  space and hyphens collapsed to one space. Every folded byte keeps the
  original byte span of the rune it came from, so matches map back to
  byte and rune offsets of the original text. Cyrillic is not folded
  (й ≠ и).
- **Automaton.** Aho-Corasick over the bytes of the folded text, with
  sorted sparse transitions, a dense root and dictionary links. Matching
  bytes of valid UTF-8 always lands on rune boundaries. A form shared by
  several entries is one pattern with several candidates.
- **Word boundaries and inflection.** A match must not start or end inside
  a word. After a name, the longest suffix from the language table that
  ends a word is taken ("Leas", "Lea's"); a bare apostrophe only after s,
  x and z. Types in `Declined` additionally take declension suffixes on
  the last word and get generated forms with swapped adjective endings on
  the other words ("Goldener Hirsch" → "Goldenen Hirschen"), at most 64
  forms per name. Declension is per type because "Leo" + "n" would
  otherwise match "Leon".
- **Overlaps** are resolved greedily by: longer span, exact before fuzzy
  before phonetic, without before with suffix, more specific type
  (`TypeOrder`, then type name), earlier start. Hits with the same span
  and rank are merged into one match with all candidates, ordered by type
  rank and ID (MAT-007). Candidate order is computed when the automaton is
  built, so `Find` only sorts when several patterns share a span.
- **Changes at run time.** The gazetteer state (entries, patterns,
  automaton) is immutable and published through an `atomic.Pointer`.
  `Add` and `Remove` rebuild under a mutex and swap; readers never block
  and always see a consistent state (MAT-008). Rebuilding 1,000 entries
  takes 5 ms, so batch changes in one `Add`.
- **Fuzzy matching** walks a rune trie of the patterns that may have errors
  from every word start, one row of the Damerau-Levenshtein (optimal string
  alignment) table per trie level, only in a band of ±max errors around the
  diagonal, and prunes subtrees whose best cell exceeds their largest
  allowed distance. A test compares it with brute force. Matches must end
  at a word end; exact occurrences are left to the automaton.
- **Phonetic matching** (Kölner Phonetik) looks up the codes of 1 to n
  words. Because short words share codes easily ("ins" and "Jonas"), a
  phonetic match also needs a similar length and at most half of the
  runes different.
- **Values** are recognized on tokens of the folded text (words, digit
  runs, single punctuation, with the white space before each). Each
  recognizer reads at a token position; all candidates are collected and
  overlaps resolved by length, then kind (custom patterns, phone, money,
  date, time, number). A value does not start inside a word or number
  ("A4", "5" in "1,5") and does not end where a word or number continues.
- **Language tables.** `Language` holds every word list and rule as data:
  suffixes, number words (a parse function, since German compounds and
  English word sequences differ), currencies, time words with
  `HalfBefore` ("halb acht" = 7:30), period words, months, weekdays,
  numeric date order, relative days with exceptions ("am Morgen" is no
  date), units. `German()` and `English()` return fresh copies to adapt.
  Weekday abbreviations are left out because they are common words ("so",
  "do").
- **Times (MAT-022)** have two readings, ascending, when the hour is 12 or
  less and nothing fixes the half of the day. German digits with "Uhr" or
  a colon are 24-hour times; English digits are not.
- **Dates** need a reference date for relative forms and for dates without
  a year; with a zero reference these are skipped instead of guessed
  (LP-2). A bare or "next" weekday is the first one after the reference
  day, "this" may be the same day, "last" the latest one before.

## Consequences

`Find` with 1,000 entries on a 30-word sentence takes 7.3 µs and 6
allocations on an M1 (MAT-032). Fuzzy matching costs about 95 µs and is off
by default. The recognizers are heuristics: they are tested on a German and
English corpus (MAT-031) and fuzzed, but they will miss unusual phrasings
and occasionally read a number as a time ("um 3 verschoben"); `Measures`
and custom patterns are the levers for such cases.
