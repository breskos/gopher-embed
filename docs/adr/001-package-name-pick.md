# ADR-001: Package name `pick` instead of `select`

Status: accepted (2026-11-26)

## Context

The requirements (`docs/04-select.md`, IDs `SEL-*`) describe a package for scoring candidates by
relevance, recency and importance, diverse selection (MMR), near-duplicate removal, selection under
token budgets and a semantic cache. The requirements call it `select`.

`select` is a reserved keyword in Go. `package select` does not compile
(`expected 'IDENT', found 'select'`), and callers could not refer to it as `select.Foo`.

## Decision

The package is named `pick` (`github.com/breskos/gopher-embed/pick`).

It is short, reads naturally at the call site (`pick.MMR`, `pick.Budget`, `pick.NewCache`) and keeps
the meaning: picking the best candidates for an LLM prompt. The client left the name to the
implementation; what matters is a well-documented, working API usable from urbs42.

Requirement IDs keep the prefix `SEL`, so existing references stay valid.

## Consequences

- README, `docs/00-vision.md` and `docs/04-select.md` refer to `pick`. The requirements file keeps
  its file name to avoid breaking links.
- Code comments and tests reference `SEL-*` IDs as before.
