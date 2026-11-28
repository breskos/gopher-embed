# ADR-022: Speed statistics and probes

Status: accepted (2026-11-28)

## Context

Applications that run gopher-embed (urbs42 first) want to show how fast the models are and
how long their own calls take, and to update the figures periodically. Until now the only
measurement was the CLI `bench`, which runs once and prints text.

## Decision

- **Package `stats`** keeps, per operation name, the calls, items and time since the last
  reset, and a window of the last 256 calls for the median, the 95th percentile, the mean per
  item and the throughput in items per second. It also reports the runtime (GOMAXPROCS, CPU
  count, heap size, goroutines). `stats.Snapshot()` returns this as a plain struct with JSON
  tags, so the application can poll it on a timer.
- **Recording is automatic** in `embed.Model.Embed` (`stats.OpEmbed`), `rerank.Reranker.Score`
  (`stats.OpRerank`) and `nli.Model.ClassifyBatch` (`stats.OpNLI`). The packages write into
  `stats.Default`. An application that does not read it pays a mutex and a few additions per
  call.
- **`stats.Probe`** runs a fixed workload several times and records it under `probe:<name>`.
  One warm-up run is not counted, so model loading and first-touch page faults do not distort
  the figures. The probe gives the same workload on every run, which makes figures comparable
  over time and between machines, independent of the application's traffic.
- **CLI `gopher-embed probe`** runs the probes for an embedding package and/or a reranker and
  prints the table or, with `-json`, the snapshot.
- Package `stats` uses only the standard library and imports no gopher-embed package, so the
  packages that record into it do not form an import cycle.

## Consequences

- Figures are per process. An application that wants machine-wide numbers reads them from each
  process.
- The window is fixed at 256 calls per operation: enough for stable percentiles, bounded in
  memory (a few kilobytes per operation).
- Probes cost time. An application should run them rarely (for example every few minutes) on
  an idle machine, not on every poll.
- The timing uses the wall clock and includes waiting for other goroutines. On a busy machine
  the figures are higher. The probe is for relative comparison, not a lab measurement.
