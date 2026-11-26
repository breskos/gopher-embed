# ADR-007: Common container for binary files

Status: accepted (2026-11-26)

## Context

Quantized models (ENC-012) and indexes (IDX-040) need a versioned format with
a checksum, and loading must never panic on damaged files (IDX-044, NFA-020).
Indexes must be written atomically (IDX-041) and deterministically (IDX-042).

## Decision

`internal/fileformat` defines one container for all binary files:
24-byte header (magic `GEMB`, four-byte kind, uint32 version, reserved flags,
uint64 payload length), payload, CRC-32C trailer. All integers are
little-endian. The payload format belongs to the kind and has its own
version.

- The payload length is in the header, so readers reject an implausible
  length before allocating, and read in chunks otherwise.
- CRC-32C (Castagnoli) detects accidental damage and is hardware-accelerated
  on amd64 and arm64. Integrity against tampering is not a goal here; model
  packages are protected by SHA-256 checksums in the manifest (API-011).
- `WriteFileAtomic` writes to a temporary file in the target directory,
  syncs, renames, and syncs the directory (not on Windows).

## Consequences

- Memory-mapping (ENC-013) can map the payload directly: it starts at a fixed
  offset of 24 bytes. Payload formats should align their arrays to 8 bytes
  relative to the payload start.
- Very large files are written in one stream with a known length
  (`NewWriter`); the CRC covers everything, so verifying it means reading the
  whole file once.
