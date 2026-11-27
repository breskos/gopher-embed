// Package match finds known names and values such as times, dates, amounts
// and phone numbers in text, with rules and without any model (MAT-001
// ff., MAT-030).
//
// # Names
//
// A Gazetteer holds known entries (persons, places, businesses, any type)
// with their variants and finds all of them in one pass over the text
// with an Aho-Corasick automaton (MAT-002). Matching is forgiving where
// German texts vary and strict where it matters:
//
//   - Case, ä/ae, ö/oe, ü/ue, ß/ss, other accents (é/e), and hyphens or
//     white space inside names do not matter: "MUELLER" finds "Müller",
//     "Hans Peter" finds "Hans-Peter" (MAT-004).
//   - Matches start and end at word boundaries: "Lea" does not match in
//     "Leander" (MAT-003).
//   - Names may carry inflection endings: "Leas", "Lea's", "Jonas'"; types
//     listed in GazetteerOptions.Declined are declined like German place
//     names: "zum Goldenen Hirschen" finds "Goldener Hirsch" (MAT-005).
//   - Overlaps are resolved: the longest match wins, then the exact one,
//     then the more specific type (MAT-006). A name shared by several
//     entries is reported once with all candidates; the caller decides
//     (MAT-007).
//   - Entries can be added and removed at any time. A change builds a new
//     automaton and swaps it in; Find keeps working on the old one
//     meanwhile and never waits (MAT-008).
//   - Optionally, names are found with typing errors (Damerau-Levenshtein,
//     0 errors up to 4 letters, 1 up to 8, else 2; MAT-010) or by sound
//     (Kölner Phonetik, MAT-012). Such matches report their distance
//     (MAT-011).
//
// Offsets are given in bytes and runes of the original text.
//
// # Values
//
// An Extractor finds phone numbers, amounts of money, times, dates and
// numbers and normalizes them (MAT-020): an amount in cents, a time in
// minutes since midnight, a date resolved against a reference date, a
// phone number as +49…. A time that may be morning or evening ("um
// sieben", "halb acht") is reported with both readings (MAT-022). Custom
// patterns are regular expressions with a conversion function (MAT-021),
// and the phone format can be replaced for a game world.
//
// # Languages
//
// The words of a language are a table (Language): German and English are
// built in (OFE-08), others are new tables. Get a copy with German or
// English and change it, for example to add a currency.
//
// Results are deterministic: the same text, entries and options give the
// same matches in the same order (LP-2). A Gazetteer and an Extractor are
// safe for concurrent use.
package match
