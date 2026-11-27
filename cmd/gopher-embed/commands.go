package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/tokenize"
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

// Files of a model package: all required files, the first available
// tokenizer file (TOK-002) and the optional files that exist.
var (
	requiredFiles  = []string{"config.json", "model.safetensors"}
	tokenizerFiles = []string{tokenize.TokenizerJSON, tokenize.SentencePiece, tokenize.VocabTxt}
	optionalFiles  = []string{
		"modules.json", "sentence_bert_config.json", "config_sentence_transformers.json",
		"1_Pooling/config.json", "LICENSE",
	}
)

// knownPrefixes are role prefixes of model families whose files do not
// declare them (ENC-030).
var knownPrefixes = []struct {
	match    string
	prefixes map[string]string
}{
	{"/multilingual-e5-", map[string]string{"query": "query: ", "passage": "passage: "}},
	{"/e5-", map[string]string{"query": "query: ", "passage": "passage: "}},
}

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
	if strings.Count(repo, "/") != 1 || strings.ContainsAny(repo, " ?#\\") || strings.Contains(repo, "..") {
		return fmt.Errorf("invalid repository %q, want owner/name", repo)
	}
	dir := *out
	if dir == "" {
		dir = filepath.Join("models", path.Base(repo))
	}
	if entries, err := os.ReadDir(dir); err == nil && len(entries) > 0 && !*force {
		return fmt.Errorf("%s exists and is not empty (use -force to overwrite)", dir)
	}

	endpoint := strings.TrimRight(e.getenv("GOPHER_EMBED_HF_ENDPOINT"), "/")
	if endpoint == "" {
		endpoint = "https://huggingface.co"
	}
	hf := &hubClient{endpoint: endpoint, http: http.DefaultClient}

	info, err := hf.modelInfo(ctx, repo, *rev)
	if err != nil {
		return err
	}
	fmt.Fprintf(e.stdout, "%s@%s (license %s)\n", repo, info.SHA, orUnknown(info.license()))
	available := map[string]bool{}
	for _, s := range info.Siblings {
		available[s.Name] = true
	}
	for _, f := range requiredFiles {
		if !available[f] {
			return fmt.Errorf("%s has no %s; only safetensors models are supported", repo, f)
		}
	}
	files := append([]string(nil), requiredFiles...)
	for _, f := range tokenizerFiles {
		if available[f] {
			files = append(files, f)
			if f == tokenize.VocabTxt {
				// do_lower_case and the special tokens of a BERT vocabulary
				files = append(files, tokenize.TokenizerConfig)
			}
			break
		}
	}
	if len(files) == len(requiredFiles) {
		return fmt.Errorf("%s has no tokenizer (%s)", repo, strings.Join(tokenizerFiles, ", "))
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, f := range append(files, optionalFiles...) {
		if !available[f] {
			continue
		}
		n, err := hf.download(ctx, repo, info.SHA, f, filepath.Join(dir, filepath.FromSlash(f)))
		if err != nil {
			return err
		}
		fmt.Fprintf(e.stdout, "  %-36s %10s\n", f, humanBytes(n))
	}

	roles := detectPrefixes(dir, repo)
	for k, v := range prefixes {
		roles[k] = v
	}
	src := embed.Source{Repo: repo, Revision: info.SHA, URL: endpoint + "/" + repo}
	m, err := embed.CreateManifest(dir, src, nullIfEmpty(roles), info.license())
	if err != nil {
		return err
	}
	fmt.Fprintf(e.stdout, "package %s: %s, %d dimensions, max %d tokens, pooling %s, normalize %v\n",
		dir, m.ID, m.Dimension, m.MaxTokens, m.Pooling, m.Normalize)
	if len(m.Prefixes) > 0 {
		keys := make([]string, 0, len(m.Prefixes))
		for k := range m.Prefixes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(e.stdout, "  prefix %s: %q\n", k, m.Prefixes[k])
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

// detectPrefixes reads the prompts of config_sentence_transformers.json and
// falls back to the table of known model families.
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

type hubClient struct {
	endpoint string
	http     *http.Client
}

type modelInfo struct {
	SHA      string `json:"sha"`
	Siblings []struct {
		Name string `json:"rfilename"`
	} `json:"siblings"`
	CardData struct {
		License any `json:"license"`
	} `json:"cardData"`
	Tags []string `json:"tags"`
}

func (m modelInfo) license() string {
	if s, ok := m.CardData.License.(string); ok && s != "" {
		return s
	}
	for _, t := range m.Tags {
		if l, ok := strings.CutPrefix(t, "license:"); ok {
			return l
		}
	}
	return ""
}

func (c *hubClient) get(ctx context.Context, u string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "gopher-embed/"+version)
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("GET %s: %s", u, resp.Status)
	}
	return resp, nil
}

func (c *hubClient) modelInfo(ctx context.Context, repo, rev string) (modelInfo, error) {
	var info modelInfo
	resp, err := c.get(ctx, c.endpoint+"/api/models/"+repo+"/revision/"+url.PathEscape(rev))
	if err != nil {
		return info, err
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<20)).Decode(&info); err != nil {
		return info, fmt.Errorf("model info: %w", err)
	}
	if len(info.SHA) < 7 {
		return info, fmt.Errorf("model info has no commit hash")
	}
	return info, nil
}

// download writes a file atomically: into a temporary file next to the
// target, renamed when complete.
func (c *hubClient) download(ctx context.Context, repo, sha, file, dst string) (int64, error) {
	resp, err := c.get(ctx, c.endpoint+"/"+repo+"/resolve/"+sha+"/"+file)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return 0, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(dst), "."+filepath.Base(dst)+".part-*")
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(bufio.NewWriterSize(tmp, 1<<20), resp.Body)
	if err == nil {
		err = tmp.Sync()
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), dst)
	}
	if err != nil {
		os.Remove(tmp.Name())
		return 0, fmt.Errorf("download %s: %w", file, err)
	}
	return n, nil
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
