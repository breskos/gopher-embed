package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/index"
)

// docLine is one input line of the index command.
type docLine struct {
	Namespace string                     `json:"namespace"`
	ID        string                     `json:"id"`
	Text      string                     `json:"text"`
	Meta      map[string]json.RawMessage `json:"meta"`
}

// parseMeta maps JSON values to typed metadata: strings, booleans, numbers
// (integers become Int, others Float), string arrays (Tags) and
// {"time": "RFC 3339"} objects (Time).
func parseMeta(raw map[string]json.RawMessage) (index.Metadata, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	m := index.Metadata{}
	for k, v := range raw {
		var x any
		if err := json.Unmarshal(v, &x); err != nil {
			return nil, err
		}
		switch t := x.(type) {
		case string:
			m[k] = index.String(t)
		case bool:
			m[k] = index.Bool(t)
		case float64:
			if t == math.Trunc(t) && math.Abs(t) < 1<<53 {
				m[k] = index.Int(int64(t))
			} else {
				m[k] = index.Float(t)
			}
		case []any:
			tags := make([]string, len(t))
			for i, e := range t {
				s, ok := e.(string)
				if !ok {
					return nil, fmt.Errorf("meta %q: arrays must contain strings", k)
				}
				tags[i] = s
			}
			m[k] = index.Tags(tags...)
		case map[string]any:
			s, ok := t["time"].(string)
			if !ok || len(t) != 1 {
				return nil, fmt.Errorf(`meta %q: objects must be {"time": "…"}`, k)
			}
			ts, err := time.Parse(time.RFC3339Nano, s)
			if err != nil {
				return nil, fmt.Errorf("meta %q: %v", k, err)
			}
			m[k] = index.Time(ts)
		default:
			return nil, fmt.Errorf("meta %q: unsupported value %s", k, v)
		}
	}
	return m, nil
}

// cmdIndex builds an index from JSON lines on stdin (IDX-043).
func cmdIndex(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("index", e, "[flags] <package> <index> < documents.jsonl")
	int8Flag := fs.Bool("int8", false, "store vectors as int8")
	keep := fs.Bool("keep-float", false, "with -int8: keep float32 vectors for rescoring")
	fileMode := fs.Bool("file", false, "write one file instead of a directory with one file per namespace (OFE-05)")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return errUsage
	}
	m, err := embed.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	sc := bufio.NewScanner(e.stdin)
	sc.Buffer(make([]byte, 0, 1<<16), 16<<20)
	var parseErr error
	line := 0
	docs := iter.Seq[index.Document](func(yield func(index.Document) bool) {
		for sc.Scan() {
			line++
			if strings.TrimSpace(sc.Text()) == "" {
				continue
			}
			var d docLine
			if err := json.Unmarshal(sc.Bytes(), &d); err != nil {
				parseErr = fmt.Errorf("line %d: %w", line, err)
				return
			}
			meta, err := parseMeta(d.Meta)
			if err != nil {
				parseErr = fmt.Errorf("line %d: %w", line, err)
				return
			}
			if !yield(index.Document{Namespace: d.Namespace, ID: d.ID, Text: d.Text, Meta: meta}) {
				return
			}
		}
		parseErr = sc.Err()
	})
	opts := index.RebuildOptions{KeepFloat: *keep}
	if *int8Flag {
		opts.Storage = index.Int8
	}
	opts.Progress = func(done int) { fmt.Fprintf(e.stderr, "\r%d documents", done) }
	ix, err := index.Rebuild(ctx, m, docs, opts)
	fmt.Fprintln(e.stderr)
	if err != nil {
		return err
	}
	if parseErr != nil {
		return parseErr
	}
	if *fileMode {
		err = ix.Save(fs.Arg(1))
	} else {
		err = ix.SaveDir(fs.Arg(1))
	}
	if err != nil {
		return err
	}
	total := 0
	for _, ns := range ix.Namespaces() {
		total += ix.Len(ns)
	}
	fmt.Fprintf(e.stdout, "wrote %s: %d entries in %d namespaces, model %s\n", fs.Arg(1), total, len(ix.Namespaces()), ix.ModelID())
	return nil
}

// cmdSearch searches an index with a text query (API-023).
func cmdSearch(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("search", e, `[flags] <index> <package> "query"`)
	nsFlag := fs.String("ns", "", "comma-separated namespaces (default: all)")
	k := fs.Int("k", 10, "number of hits")
	role := fs.String("role", "query", "role of the query text")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 3 || *k < 1 {
		fs.Usage()
		return errUsage
	}
	m, err := embed.Load(fs.Arg(1))
	if err != nil {
		return err
	}
	ix, err := index.Open(fs.Arg(0), index.LoadOptions{ModelID: m.ModelID()})
	if err != nil {
		return err
	}
	v, err := m.EmbedOne(ctx, fs.Arg(2), embed.Role(*role))
	if err != nil {
		return err
	}
	namespaces := ix.Namespaces()
	if *nsFlag != "" {
		namespaces = strings.Split(*nsFlag, ",")
	}
	hits, err := ix.Search(index.Query{Vector: v, Namespaces: namespaces, K: *k, ModelID: m.ModelID()})
	if err != nil {
		return err
	}
	for i, h := range hits {
		fmt.Fprintf(e.stdout, "%2d  %.4f  %s/%s%s\n", i+1, h.Score, h.Namespace, h.ID, formatMeta(h.Meta))
	}
	return nil
}

func formatMeta(m index.Metadata) string {
	if len(m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = k + "=" + m[k].String()
	}
	return "  " + strings.Join(parts, " ")
}

// cmdInspect prints namespaces, sizes and the model of an index (API-026).
func cmdInspect(args []string, e env) error {
	fs := newFlagSet("inspect", e, "<index>")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return errUsage
	}
	path := fs.Arg(0)
	ix, err := index.Open(path, index.LoadOptions{})
	if err != nil {
		return err
	}
	size := int64(0)
	filepath.Walk(path, func(_ string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			size += info.Size()
		}
		return nil
	})
	o := ix.Options()
	fmt.Fprintf(e.stdout, "model      %s\n", o.ModelID)
	fmt.Fprintf(e.stdout, "dimension  %d\n", o.Dim)
	storage := o.Storage.String()
	if o.KeepFloat {
		storage += " + float32"
	}
	fmt.Fprintf(e.stdout, "storage    %s\n", storage)
	fmt.Fprintf(e.stdout, "file size  %s\n", humanBytes(size))
	total := 0
	for _, ns := range ix.Namespaces() {
		s := ix.Stats(ns)
		total += s.Live
		fmt.Fprintf(e.stdout, "  %-30s %8d entries  %10s\n", ns, s.Live, humanBytes(int64(s.Bytes)))
	}
	fmt.Fprintf(e.stdout, "total      %d entries in %d namespaces\n", total, len(ix.Namespaces()))
	return nil
}
