# ADR-005: Error values across packages

Status: accepted (2026-11-26)

## Context

API-003 asks for typed errors that callers check with `errors.Is`, for
example `ErrUnsupportedArchitecture`, `ErrModelMismatch`, `ErrCorruptFile`,
`ErrDimensionMismatch`. Several packages need some of them. LP-6 requires
that each package is usable on its own.

## Decision

- Each package exports the sentinel errors it returns
  (`index.ErrDimensionMismatch`, `encoder.ErrUnsupportedArchitecture`, ...).
- Errors from shared internals (`internal/fileformat.ErrCorrupt`) are wrapped
  by the public package with `%w` into its own sentinel, so callers never need
  an internal package.
- `embed` re-exports the errors a typical caller needs as variables that refer
  to the same values (`var ErrModelMismatch = index.ErrModelMismatch`).
- Programming errors (vectors of different length passed to `vec`, buffers
  too small for a kernel) panic, as in the standard library. Malformed input
  data or files never panic (NFA-020).

## Consequences

`errors.Is(err, embed.ErrModelMismatch)` and
`errors.Is(err, index.ErrModelMismatch)` are equivalent. No extra shared
error package is needed.
