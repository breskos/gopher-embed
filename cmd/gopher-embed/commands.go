package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/fetch"
)

func newFlagSet(name string, e env, usage string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(e.stderr)
	fs.Usage = func() {
		fmt.Fprintf(e.stderr, "Usage: gopher-embed %s %s\n\nFlags:\n", name, usage)
		fs.PrintDefaults()
	}
	return fs
}

func parse(fs *flag.FlagSet, args []string) error {
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return errUsage
		}
		return errUsage
	}
	return nil
}

// --- manifest -----------------------------------------------------------

func cmdManifest(args []string, e env) error {
	fs := newFlagSet("manifest", e, "[flags] <dir>")
	repo := fs.String("repo", "", "model repository, e.g. intfloat/multilingual-e5-small (required)")
	rev := fs.String("revision", "", "revision of the files (required)")
	license := fs.String("license", "", "license of the model")
	prefixes := prefixFlags{}
	fs.Var(prefixes, "prefix", "prefix for a role as role=text, repeatable (e.g. query='query: ')")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *repo == "" || *rev == "" {
		fs.Usage()
		return errUsage
	}
	m, err := embed.CreateManifest(fs.Arg(0), embed.Source{Repo: *repo, Revision: *rev}, nullIfEmpty(prefixes), *license)
	if err != nil {
		return err
	}
	fmt.Fprintf(e.stdout, "wrote %s (%s, %d files)\n", filepath.Join(fs.Arg(0), embed.ManifestFile), m.ID, len(m.Files))
	return nil
}

func nullIfEmpty(p map[string]string) map[string]string {
	if len(p) == 0 {
		return nil
	}
	return p
}

// --- fetch --------------------------------------------------------------

func cmdFetch(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("fetch", e, "[flags] [<repo>]  (default: "+embed.DefaultModel.Repo+")")
	rev := fs.String("revision", "", "branch, tag or commit; the package records the resolved commit (default: main, or the pinned revision of the default model)")
	out := fs.String("out", "", "package directory (default models/<model name>)")
	force := fs.Bool("force", false, "overwrite an existing package directory")
	prefixes := prefixFlags{}
	fs.Var(prefixes, "prefix", "prefix for a role as role=text, repeatable; overrides detected prefixes")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() > 1 {
		fs.Usage()
		return errUsage
	}
	repo := embed.DefaultModel.Repo
	if fs.NArg() == 1 {
		repo = fs.Arg(0)
	}
	if *rev == "" {
		*rev = "main"
		if repo == embed.DefaultModel.Repo {
			*rev = embed.DefaultModel.Revision
		}
	}
	dir := *out
	if dir == "" {
		dir = filepath.Join("models", path.Base(repo))
	}
	if entries, err := os.ReadDir(dir); err == nil && len(entries) > 0 && !*force {
		return fmt.Errorf("%s exists and is not empty (use -force to overwrite)", dir)
	}

	client := fetch.Client{
		Endpoint:  e.getenv("GOPHER_EMBED_HF_ENDPOINT"),
		HTTP:      http.DefaultClient,
		UserAgent: "gopher-embed/" + version,
	}
	m, err := fetch.Package(ctx, client, repo, *rev, dir, e.stdout)
	if err != nil {
		return err
	}

	roles := detectPrefixes(dir, repo)
	for k, v := range prefixes {
		roles[k] = v
	}
	endpoint := strings.TrimRight(client.Endpoint, "/")
	if endpoint == "" {
		endpoint = fetch.DefaultEndpoint
	}
	src := embed.Source{Repo: repo, Revision: m.SHA, URL: endpoint + "/" + repo}
	mf, err := embed.CreateManifest(dir, src, nullIfEmpty(roles), orUnknown(m.License))
	if err != nil {
		return err
	}
	fmt.Fprintf(e.stdout, "package %s: %s, %d dimensions, max %d tokens, pooling %s, normalize %v\n",
		dir, mf.ID, mf.Dimension, mf.MaxTokens, mf.Pooling, mf.Normalize)
	if len(mf.Prefixes) > 0 {
		keys := make([]string, 0, len(mf.Prefixes))
		for k := range mf.Prefixes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(e.stdout, "  prefix %s: %q\n", k, mf.Prefixes[k])
		}
	}
	return nil
}

func orUnknown(s string) string {
	if s == "" {
		return "unknown"
	}
	return s
}

// knownPrefixes are role prefixes of model families whose files do not
// declare them (ENC-030).
var knownPrefixes = []struct {
	match    string
	prefixes map[string]string
}{
	{"/multilingual-e5-", map[string]string{"query": "query: ", "passage": "passage: "}},
	{"/e5-", map[string]string{"query": "query: ", "passage": "passage: "}},
}

func detectPrefixes(dir, repo string) map[string]string {
	out := map[string]string{}
	var cfg struct {
		Prompts map[string]string `json:"prompts"`
	}
	if data, err := os.ReadFile(filepath.Join(dir, "config_sentence_transformers.json")); err == nil {
		if json.Unmarshal(data, &cfg) == nil {
			for k, v := range cfg.Prompts {
				if k == "document" {
					k = "passage"
				}
				out[k] = v
			}
		}
	}
	if len(out) > 0 {
		return out
	}
	for _, kp := range knownPrefixes {
		if strings.Contains("/"+strings.ToLower(repo), kp.match) {
			for k, v := range kp.prefixes {
				out[k] = v
			}
			break
		}
	}
	return out
}

func humanBytes(n int64) string {
	switch {
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	}
	return fmt.Sprintf("%d B", n)
}

// --- embed --------------------------------------------------------------

func cmdEmbed(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("embed", e, "[flags] <package> < texts")
	role := fs.String("role", "passage", "role of the texts: query, passage or a role of the package")
	batch := fs.Int("batch", 64, "texts per batch")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *batch < 1 {
		fs.Usage()
		return errUsage
	}
	m, err := embed.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	sc := bufio.NewScanner(e.stdin)
	sc.Buffer(make([]byte, 0, 1<<16), 16<<20)
	w := bufio.NewWriter(e.stdout)
	defer w.Flush()
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	var texts []string
	flush := func() error {
		if len(texts) == 0 {
			return nil
		}
		vecs, err := m.Embed(ctx, texts, embed.Role(*role))
		if err != nil {
			return err
		}
		for i, v := range vecs {
			if err := enc.Encode(struct {
				Text      string    `json:"text"`
				Model     string    `json:"model"`
				Embedding []float32 `json:"embedding"`
			}{texts[i], m.ModelID(), v}); err != nil {
				return err
			}
		}
		texts = texts[:0]
		return nil
	}
	for sc.Scan() {
		texts = append(texts, sc.Text())
		if len(texts) == *batch {
			if err := flush(); err != nil {
				return err
			}
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return flush()
}
