package main

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"time"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/internal/qualityset"
)

// cmdBench measures load time, memory, latency and throughput of a model
// package on this machine (API-024, LP-8).
func cmdBench(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("bench", e, "[flags] <package>")
	runs := fs.Int("n", 30, "measured runs for latency")
	batch := fs.Int("batch", 64, "texts per batch for throughput")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *runs < 1 || *batch < 1 {
		fs.Usage()
		return errUsage
	}
	dir := fs.Arg(0)

	runtime.GC()
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	all, err := embed.Load(dir)
	if err != nil {
		return err
	}
	loadTime := time.Since(start)
	runtime.GC()
	var after runtime.MemStats
	runtime.ReadMemStats(&after)
	one, err := embed.Load(dir, embed.WithWorkers(1))
	if err != nil {
		return err
	}

	texts := qualityset.Texts()
	short := texts[0]
	tokens := all.Tokenizer().Encode(short).Len()
	fmt.Fprintf(e.stdout, "model      %s\n", all.ModelID())
	fmt.Fprintf(e.stdout, "machine    %s/%s, %d CPUs, %s\n", runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), runtime.Version())
	fmt.Fprintf(e.stdout, "load       %v\n", loadTime.Round(time.Millisecond))
	fmt.Fprintf(e.stdout, "memory     %s heap after load\n", humanBytes(int64(after.HeapAlloc)-int64(before.HeapAlloc)))

	// Tokenizer latency.
	tok := all.Tokenizer()
	t0 := time.Now()
	for range 1000 {
		tok.Encode(short)
	}
	fmt.Fprintf(e.stdout, "tokenize   %v per sentence (%d tokens)\n", (time.Since(t0) / 1000).Round(100*time.Nanosecond), tokens)

	for _, c := range []struct {
		name string
		m    *embed.Model
	}{{"1 core", one}, {fmt.Sprintf("%d cores", runtime.GOMAXPROCS(0)), all}} {
		lat, err := latency(ctx, c.m, short, *runs)
		if err != nil {
			return err
		}
		fmt.Fprintf(e.stdout, "sentence   %-8s median %v, p90 %v\n", c.name, lat[len(lat)/2].Round(100*time.Microsecond), lat[len(lat)*9/10].Round(100*time.Microsecond))
	}
	in := make([]string, *batch)
	for i := range in {
		in[i] = texts[i%len(texts)]
	}
	for _, c := range []struct {
		name string
		m    *embed.Model
	}{{"1 core", one}, {fmt.Sprintf("%d cores", runtime.GOMAXPROCS(0)), all}} {
		t0 := time.Now()
		if _, err := c.m.Embed(ctx, in, embed.Passage); err != nil {
			return err
		}
		d := time.Since(t0)
		fmt.Fprintf(e.stdout, "throughput %-8s %.0f sentences/s (batch of %d)\n", c.name, float64(len(in))/d.Seconds(), len(in))
	}
	return nil
}

func latency(ctx context.Context, m *embed.Model, text string, runs int) ([]time.Duration, error) {
	if _, err := m.EmbedOne(ctx, text, embed.Query); err != nil { // warm up
		return nil, err
	}
	out := make([]time.Duration, runs)
	for i := range out {
		t0 := time.Now()
		if _, err := m.EmbedOne(ctx, text, embed.Query); err != nil {
			return nil, err
		}
		out[i] = time.Since(t0)
	}
	sort.Slice(out, func(a, b int) bool { return out[a] < out[b] })
	return out, nil
}
