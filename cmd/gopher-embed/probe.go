package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/rerank"
	"github.com/breskos/gopher-embed/stats"
)

// probeTexts is the fixed workload of the embedding probe.
var probeTexts = []string{
	"Lea trinkt Kaffee im Café Krone.",
	"Der Bus nach Hamburg fährt um acht.",
	"Berlin ist die Hauptstadt der Bundesrepublik Deutschland.",
	"Die Berliner Mauer wurde im August 1961 errichtet.",
	"In Österreich ist Deutsch die Amtssprache.",
	"Das Sonnensystem besteht aus acht Planeten.",
	"Die Bibliothek schließt am Samstag um zwölf Uhr.",
	"Bitte reichen Sie den Antrag bis Ende des Monats ein.",
	"Der Zug hatte zehn Minuten Verspätung wegen eines Signalfehlers.",
	"Im Herbst fallen die Blätter von den Bäumen im Park.",
	"Die Firma stellt seit 1998 Werkzeugmaschinen her.",
	"Wer die Schlüssel verloren hat, meldet sich bitte am Empfang.",
	"Das Rezept braucht zwei Eier, Mehl und etwas Milch.",
	"Die Ausstellung zeigt Gemälde aus dem neunzehnten Jahrhundert.",
	"Nach dem Regen war die Straße rutschig und nass.",
	"Die Gemeinde plant einen neuen Radweg entlang des Flusses.",
}

// probeQuery and probePassages are the fixed workload of the reranking probe:
// one query and twenty passages, the number of candidates of a retrieval.
const probeQuery = "Wie heißt die Hauptstadt von Deutschland?"

var probePassages = func() []string {
	out := make([]string, 0, 20)
	for i := range 20 {
		out = append(out, probeTexts[i%len(probeTexts)])
	}
	return out
}()

// cmdProbe measures the speed of the embedding model and of a reranker on
// fixed workloads and prints the figures. Applications can do the same
// periodically with package stats.
func cmdProbe(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("probe", e, "[flags]  measure embedding and reranking speed on fixed workloads")
	embedDir := fs.String("embed", "", "embedding package directory to measure")
	rerankSize := fs.String("rerank", "", "reranker to measure: large or small")
	root := fs.String("root", "models", "directory where the reranker packages are downloaded to")
	runs := fs.Int("runs", 10, "measured runs per workload, after one warm-up run")
	asJSON := fs.Bool("json", false, "print the statistics snapshot as JSON")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 0 || (*embedDir == "" && *rerankSize == "") {
		fs.Usage()
		return errUsage
	}

	var results []stats.OpStats
	if *embedDir != "" {
		m, err := embed.Load(*embedDir)
		if err != nil {
			return err
		}
		op, err := stats.Probe(ctx, "embed:"+m.ModelID(), len(probeTexts), *runs, func(ctx context.Context) error {
			_, err := m.Embed(ctx, probeTexts, embed.Passage)
			return err
		})
		if err != nil {
			return err
		}
		results = append(results, op)
	}
	if *rerankSize != "" {
		size, err := rerank.ParseSize(*rerankSize)
		if err != nil {
			return err
		}
		r, err := rerank.Setup(ctx, *root, size)
		if err != nil {
			return err
		}
		op, err := stats.Probe(ctx, "rerank:"+size.String(), len(probePassages), *runs, func(ctx context.Context) error {
			_, err := r.Score(ctx, probeQuery, probePassages)
			return err
		})
		if err != nil {
			return err
		}
		results = append(results, op)
	}

	snap := stats.Snapshot()
	if *asJSON {
		enc := json.NewEncoder(e.stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(snap)
	}
	fmt.Fprintf(e.stdout, "%-40s %6s %8s %12s %12s %12s %12s\n", "workload", "runs", "items", "p50", "p95", "per item", "items/s")
	for _, op := range results {
		items := op.Items / max(op.Calls, 1)
		fmt.Fprintf(e.stdout, "%-40s %6d %8d %12s %12s %12s %12.1f\n",
			op.Name, op.WindowCalls, items, dur(op.P50), dur(op.P95), dur(op.PerItem), op.ItemsPerSecond)
	}
	fmt.Fprintf(e.stdout, "runtime: GOOS %s, GOARCH %s, %d CPUs, GOMAXPROCS %d, heap %s\n",
		snap.Runtime.GOOS, snap.Runtime.GOARCH, snap.Runtime.NumCPU, snap.Runtime.GOMAXPROCS, humanBytes(int64(snap.Runtime.HeapBytes)))
	return nil
}

func dur(d time.Duration) string {
	return strings.TrimSpace(fmt.Sprintf("%.2f ms", float64(d)/float64(time.Millisecond)))
}
