# Guide: speed statistics and probes

gopher-embed records how long its calls take and can measure the models on a fixed workload.
An application reads these figures and shows them, for example in a dashboard that updates every
few seconds. This guide covers the API, the probes, and the figures measured on Apple M1.

## What is recorded

Every call of these operations is recorded in `stats.Default`:

| Operation | Recorded by | Items |
|---|---|---|
| `embed` | `embed.Model.Embed` | texts |
| `rerank` | `rerank.Reranker.Score` | passages (candidates) |
| `nli` | `nli.Model.ClassifyBatch` | pairs |
| `probe:<name>` | `stats.Probe` | the workload's items |

Per operation the snapshot reports:

- `calls`, `items`, `total_ns`: totals since the last `stats.Reset()`.
- `window_calls`: number of recent calls the window holds (at most 256).
- `p50_ns`, `p95_ns`: duration of one call over the window.
- `per_item_ns`: mean time per item over the window.
- `items_per_second`: throughput over the window.
- `last`: time of the last call.

The snapshot also has `runtime`: `gomaxprocs`, `num_cpu`, `goos`, `goarch`, `heap_bytes`,
`num_goroutine`.

## Reading the figures in an application

```go
import "github.com/breskos/gopher-embed/stats"

// Once, at start-up.
ticker := time.NewTicker(10 * time.Second)
defer ticker.Stop()
for range ticker.C {
	s := stats.Snapshot()
	// s.Ops: one entry per operation, sorted by name.
	// s.Runtime: the machine and process the figures were taken in.
	render(s)
}
```

`stats.Snapshot()` is cheap (a copy of the windows under a mutex), so a timer of a few seconds is
fine. For a web interface, marshal the snapshot as JSON; the field names are documented in the
struct tags of `stats.Report`.

Figures are per process. Each application process reports its own calls.

## Probes: a fixed workload

Real traffic changes from one moment to the next. A probe runs the same work every time:

```go
op, err := stats.Probe(ctx, "rerank-large", len(passages), 10, func(ctx context.Context) error {
	_, err := reranker.Score(ctx, query, passages)
	return err
})
```

`Probe` runs the function once as a warm-up (not counted), then `runs` times, and records each run
under `probe:<name>`. The returned `op` holds the figures of these runs only. Run probes rarely
(for example every few minutes) on an otherwise quiet machine. They cost real computation.

From the command line the same is available for the embedding model and the rerankers:

```bash
gopher-embed probe -embed models/multilingual-e5-small -runs 10
gopher-embed probe -rerank small -root models -runs 10
gopher-embed probe -rerank large -root models -runs 5 -json
```

`-rerank` downloads the reranker into `-root` if it is not there yet (see
[guide-rerank.md](guide-rerank.md)). `-json` prints the full snapshot, including the probe
results, for a dashboard.

## Measured speed (Apple M1, 8 cores, Go, this version)

Probe workloads: embedding 16 German sentences per call; reranking one query with 20 passages per
call. Figures are from `gopher-embed probe` on the same machine, 10 runs for the small models and 5
for the large reranker.

| Workload | p50 per call | p95 per call | per item (p50) | items per second |
|---|---|---|---|---|
| embed `multilingual-e5-small` (16 sentences) | 132 ms | 177 ms | 8.8 ms | 114 |
| rerank `mmarco-mMiniLMv2-L12` small (20 pairs) | 262 ms | 338 ms | 14 ms | 71 |
| rerank `bge-reranker-v2-m3` large (20 pairs) | 4.39 s | 5.33 s | 224 ms | 4.5 |

These figures are for one process on one M1 and for short texts (one sentence per text, about
11 to 20 tokens). Real passages are longer, and the cost grows faster than linearly with length.
Measured with German Wikipedia passages from GermanDPR (about 100 to 300 tokens each, see
[guide-rerank.md](guide-rerank.md)): the Small reranker needs about 0.56 s per pair, and the Large
reranker needed more than 30 minutes for 20 queries (400 pairs), so it is far slower than the probe
suggests. Plan the workload of a probe like the real one, or measure with real texts.

These are not the Mac mini or Mac Studio numbers; run `gopher-embed probe` there to get them. The quality of the rerankers on the same machine is measured
in [guide-rerank.md](guide-rerank.md).

## Notes

- The window of 256 calls gives stable percentiles without unbounded memory.
- Throughput is items divided by the time of the calls in the window. With concurrent calls the
  figure can exceed the single-call rate.
- Timing uses the wall clock. On a loaded machine the numbers are higher. Compare figures from the
  same machine and load.
