package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/internal/testcorpus"
)

func runCLI(t *testing.T, stdin string, getenv func(string) string, args ...string) (int, string, string) {
	t.Helper()
	if getenv == nil {
		getenv = func(string) string { return "" }
	}
	var out, errOut bytes.Buffer
	code := run(context.Background(), args, env{strings.NewReader(stdin), &out, &errOut, getenv})
	return code, out.String(), errOut.String()
}

func TestRun(t *testing.T) {
	tests := []struct {
		args     []string
		code     int
		stdout   string
		stderrIn string
	}{
		{nil, 2, "", "Usage:"},
		{[]string{"version"}, 0, "dev\n", ""},
		{[]string{"help"}, 0, "Usage:", ""},
		{[]string{"nope"}, 2, "", `unknown command "nope"`},
		{[]string{"embed"}, 2, "", "Usage: gopher-embed embed"},
		{[]string{"embed", "-h"}, 2, "", "-role"},
		{[]string{"manifest", "dir"}, 2, "", "-repo"},
		{[]string{"fetch", "a/b", "c/d"}, 2, "", "Usage: gopher-embed fetch"},
		{[]string{"fetch", "not-a-repo"}, 1, "", "invalid repository"},
		{[]string{"fetch", "-prefix", "noequals", "a/b"}, 2, "", "role=text"},
		{[]string{"embed", "does-not-exist"}, 1, "", "manifest.json"},
	}
	for _, tt := range tests {
		code, out, errOut := runCLI(t, "", nil, tt.args...)
		if code != tt.code {
			t.Errorf("run(%q) = %d, want %d (stderr %q)", tt.args, code, tt.code, errOut)
		}
		if !strings.Contains(out, tt.stdout) {
			t.Errorf("run(%q) stdout = %q, want it to contain %q", tt.args, out, tt.stdout)
		}
		if !strings.Contains(errOut, tt.stderrIn) {
			t.Errorf("run(%q) stderr = %q, want it to contain %q", tt.args, errOut, tt.stderrIn)
		}
	}
}

// fakeHub serves the tiny model like the Hugging Face API.
func fakeHub(t *testing.T, repo, sha string) *httptest.Server {
	t.Helper()
	src := filepath.Join(testcorpus.TinyModelDir(), "wordpiece")
	files := map[string]string{}
	for _, f := range []string{"config.json", "model.safetensors", "tokenizer.json", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json"} {
		files[f] = filepath.Join(src, filepath.FromSlash(f))
	}
	return fakeHubFiles(t, repo, sha, files)
}

// fakeHubFiles serves the given files (name → local path).
func fakeHubFiles(t *testing.T, repo, sha string, files map[string]string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/"+repo+"/revision/main", func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Header.Get("User-Agent"), "gopher-embed/") {
			t.Errorf("User-Agent %q", r.Header.Get("User-Agent"))
		}
		var sib []map[string]string
		for f := range files {
			sib = append(sib, map[string]string{"rfilename": f})
		}
		json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib, "cardData": map[string]any{"license": "mit"}})
	})
	mux.HandleFunc("/"+repo+"/resolve/"+sha+"/", func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/"+repo+"/resolve/"+sha+"/")
		p, ok := files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		http.ServeFile(w, r, p)
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

// API-020, API-022: fetch builds a package that embed can use.
func TestFetchAndEmbed(t *testing.T) {
	const repo, sha = "acme/multilingual-e5-tiny", "0123456789abcdef"
	srv := fakeHub(t, repo, sha)
	getenv := func(k string) string {
		if k == "GOPHER_EMBED_HF_ENDPOINT" {
			return srv.URL
		}
		return ""
	}
	dir := filepath.Join(t.TempDir(), "pkg")
	code, out, errOut := runCLI(t, "", getenv, "fetch", "-out", dir, "-prefix", "instruct=Instruct: ", repo)
	if code != 0 {
		t.Fatalf("fetch: %d %s", code, errOut)
	}
	for _, want := range []string{repo + "@" + sha, "license mit", "32 dimensions", `prefix query: "query: "`, `prefix instruct: "Instruct: "`} {
		if !strings.Contains(out, want) {
			t.Errorf("fetch output lacks %q:\n%s", want, out)
		}
	}
	m, err := embed.ReadManifest(dir)
	if err != nil {
		t.Fatal(err)
	}
	if m.ID != repo+"@"+sha+"/float32" || m.License != "mit" || m.Prefixes["passage"] != "passage: " {
		t.Errorf("manifest %+v", m)
	}
	// A second fetch into the same directory needs -force.
	if code, _, errOut := runCLI(t, "", getenv, "fetch", "-out", dir, repo); code != 1 || !strings.Contains(errOut, "-force") {
		t.Errorf("second fetch: %d %s", code, errOut)
	}

	code, out, errOut = runCLI(t, "Lea trinkt Kaffee.\nWo trinkt Lea Kaffee?\n", nil, "embed", "-role", "query", "-batch", "1", dir)
	if code != 0 {
		t.Fatalf("embed: %d %s", code, errOut)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 2 {
		t.Fatalf("embed output: %q", out)
	}
	var rec struct {
		Text      string    `json:"text"`
		Model     string    `json:"model"`
		Embedding []float32 `json:"embedding"`
	}
	if err := json.Unmarshal([]byte(lines[1]), &rec); err != nil {
		t.Fatal(err)
	}
	if rec.Text != "Wo trinkt Lea Kaffee?" || len(rec.Embedding) != 32 || rec.Model != m.ID {
		t.Errorf("record %+v", rec)
	}
	if code, _, errOut := runCLI(t, "x\n", nil, "embed", "-role", "nope", dir); code != 1 || !strings.Contains(errOut, "unknown role") {
		t.Errorf("unknown role: %d %s", code, errOut)
	}
}

// OFE-01: fetch without arguments downloads the default model at its
// pinned revision.
func TestFetchDefaultModel(t *testing.T) {
	srv := fakeHub(t, embed.DefaultModel.Repo, embed.DefaultModel.Revision)
	// fakeHub answers revision "main"; the default model must ask for its
	// pinned revision instead, so serve that too.
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/"+embed.DefaultModel.Repo+"/revision/"+embed.DefaultModel.Revision, func(w http.ResponseWriter, r *http.Request) {
		r.URL.Path = "/api/models/" + embed.DefaultModel.Repo + "/revision/main"
		srv.Config.Handler.ServeHTTP(w, r)
	})
	mux.Handle("/", srv.Config.Handler)
	pinned := httptest.NewServer(mux)
	t.Cleanup(pinned.Close)
	getenv := func(k string) string {
		if k == "GOPHER_EMBED_HF_ENDPOINT" {
			return pinned.URL
		}
		return ""
	}
	dir := filepath.Join(t.TempDir(), "default")
	code, out, errOut := runCLI(t, "", getenv, "fetch", "-out", dir)
	if code != 0 {
		t.Fatalf("fetch: %d %s", code, errOut)
	}
	if !strings.Contains(out, embed.DefaultModel.Repo+"@"+embed.DefaultModel.Revision) {
		t.Errorf("output: %s", out)
	}
	m, err := embed.ReadManifest(dir)
	if err != nil {
		t.Fatal(err)
	}
	if m.Prefixes["query"] != "query: " {
		t.Errorf("prefixes %v", m.Prefixes)
	}
}

func TestFetchErrors(t *testing.T) {
	srv := fakeHub(t, "acme/model", "0123456789abcdef")
	getenv := func(k string) string {
		if k == "GOPHER_EMBED_HF_ENDPOINT" {
			return srv.URL
		}
		return ""
	}
	if code, _, errOut := runCLI(t, "", getenv, "fetch", "-out", t.TempDir()+"/x", "acme/other"); code != 1 || !strings.Contains(errOut, "404") {
		t.Errorf("unknown repo: %d %s", code, errOut)
	}
}

// TOK-002: a model without tokenizer.json is fetched with vocab.txt and
// tokenizer_config.json and embeds like the original.
func TestFetchVocabTxt(t *testing.T) {
	const repo, sha = "acme/bert-tiny", "fedcba9876543210"
	src := filepath.Join(testcorpus.TinyModelDir(), "wordpiece")
	files := map[string]string{
		"vocab.txt":             filepath.Join(testcorpus.TinyModelDir(), "vocab", "vocab.txt"),
		"tokenizer_config.json": filepath.Join(testcorpus.TinyModelDir(), "vocab", "tokenizer_config.json"),
	}
	for _, f := range []string{"config.json", "model.safetensors", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json"} {
		files[f] = filepath.Join(src, filepath.FromSlash(f))
	}
	srv := fakeHubFiles(t, repo, sha, files)
	getenv := func(k string) string {
		if k == "GOPHER_EMBED_HF_ENDPOINT" {
			return srv.URL
		}
		return ""
	}
	dir := filepath.Join(t.TempDir(), "pkg")
	if code, _, errOut := runCLI(t, "", getenv, "fetch", "-out", dir, repo); code != 0 {
		t.Fatalf("fetch: %d %s", code, errOut)
	}
	m, err := embed.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := embed.Load(src)
	if err != nil {
		t.Skipf("reference package: %v", err)
	}
	a, err := m.EmbedOne(context.Background(), "Lea trinkt Kaffee im Café Krone.", embed.Passage)
	if err != nil {
		t.Fatal(err)
	}
	b, err := ref.EmbedOne(context.Background(), "Lea trinkt Kaffee im Café Krone.", embed.Passage)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("vocab.txt package embeds differently at %d: %v vs %v", i, a[i], b[i])
		}
	}

	delete(files, "vocab.txt")
	srv2 := fakeHubFiles(t, repo, sha, files)
	getenv2 := func(k string) string {
		if k == "GOPHER_EMBED_HF_ENDPOINT" {
			return srv2.URL
		}
		return ""
	}
	if code, _, errOut := runCLI(t, "", getenv2, "fetch", "-out", t.TempDir()+"/x", repo); code != 1 || !strings.Contains(errOut, "no tokenizer") {
		t.Errorf("fetch without tokenizer: %d %s", code, errOut)
	}
}

func TestManifestCommand(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(testcorpus.TinyModelDir(), "xlmr")
	for _, f := range []string{"config.json", "model.safetensors", "tokenizer.json", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json"} {
		data, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		os.MkdirAll(filepath.Dir(filepath.Join(dir, f)), 0o755)
		os.WriteFile(filepath.Join(dir, f), data, 0o644)
	}
	code, out, errOut := runCLI(t, "", nil, "manifest", "-repo", "a/b", "-revision", "r1", "-prefix", "query=q: ", dir)
	if code != 0 || !strings.Contains(out, "a/b@r1/float32") {
		t.Fatalf("manifest: %d %q %q", code, out, errOut)
	}
	if _, err := embed.Load(dir); err != nil {
		t.Errorf("Load after manifest: %v", err)
	}
	if code, _, _ := runCLI(t, "", nil, "manifest", "-repo", "a/b", "-revision", "r1", t.TempDir()); code != 1 {
		t.Errorf("manifest of empty dir: %d", code)
	}
}

func TestHumanBytes(t *testing.T) {
	for n, want := range map[int64]string{12: "12 B", 2048: "2.0 KB", 3 << 20: "3.0 MB"} {
		if got := humanBytes(n); got != want {
			t.Errorf("humanBytes(%d) = %q", n, got)
		}
	}
}

// API-021: quantize writes a working int8 package and reports quality.
func TestQuantizeCommand(t *testing.T) {
	src := filepath.Join(testcorpus.TinyModelDir(), "xlmr")
	dst := filepath.Join(t.TempDir(), "int8")
	code, out, errOut := runCLI(t, "", nil, "quantize", src, dst)
	// The tiny model has random weights, so the quality check may fail; the
	// package must be written and loadable either way.
	if code != 0 && !strings.Contains(errOut, "quality limits") {
		t.Fatalf("quantize: %d %s", code, errOut)
	}
	for _, want := range []string{"/int8, weights", "mean cosine", "recall@10 loss"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	m, err := embed.Load(dst)
	if err != nil {
		t.Fatal(err)
	}
	if m.Manifest().Quantization != "int8" || !strings.HasSuffix(m.ModelID(), "/int8") {
		t.Errorf("manifest %+v", m.Manifest())
	}
	if _, err := os.Stat(filepath.Join(dst, "model.safetensors")); err == nil {
		t.Error("float weights copied")
	}
	if code, _, errOut := runCLI(t, "", nil, "quantize", dst, filepath.Join(t.TempDir(), "x")); code != 1 || !strings.Contains(errOut, "already int8") {
		t.Errorf("quantizing int8 again: %d %s", code, errOut)
	}
	if code, _, errOut := runCLI(t, "", nil, "quantize", src, dst); code != 1 || !strings.Contains(errOut, "-force") {
		t.Errorf("existing target: %d %s", code, errOut)
	}
	if code, _, _ := runCLI(t, "", nil, "quantize", src); code != 2 {
		t.Errorf("missing argument: %d", code)
	}
}

// API-024
func TestBenchCommand(t *testing.T) {
	code, out, errOut := runCLI(t, "", nil, "bench", "-n", "3", "-batch", "4", filepath.Join(testcorpus.TinyModelDir(), "wordpiece"))
	if code != 0 {
		t.Fatalf("bench: %d %s", code, errOut)
	}
	for _, want := range []string{"model ", "load ", "memory ", "tokenize ", "sentence ", "throughput "} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if code, _, _ := runCLI(t, "", nil, "bench"); code != 2 {
		t.Errorf("missing argument: %d", code)
	}
	if code, _, _ := runCLI(t, "", nil, "bench", t.TempDir()); code != 1 {
		t.Errorf("no package: %d", code)
	}
}

const docsJSONL = `{"namespace":"lea","id":"m1","text":"Lea trinkt Kaffee im Café Krone.","meta":{"wichtig":3,"gewicht":0.5,"privat":true,"themen":["kaffee"],"wann":{"time":"2026-11-27T08:00:00Z"},"art":"erinnerung"}}
{"namespace":"lea","id":"m2","text":"Der Bus nach Hamburg fährt um acht."}

{"namespace":"jonas","id":"m1","text":"Jonas repariert sein Fahrrad."}
`

// API-023, API-026, IDX-043: build, search and inspect an index.
func TestIndexSearchInspect(t *testing.T) {
	pkg := filepath.Join(testcorpus.TinyModelDir(), "wordpiece")
	for _, flags := range [][]string{nil, {"-int8", "-keep-float"}, {"-file"}} {
		out := filepath.Join(t.TempDir(), "idx")
		args := append(append([]string{"index"}, flags...), pkg, out)
		code, stdout, errOut := runCLI(t, docsJSONL, nil, args...)
		if code != 0 || !strings.Contains(stdout, "3 entries in 2 namespaces") {
			t.Fatalf("index %v: %d %q %q", flags, code, stdout, errOut)
		}
		code, stdout, errOut = runCLI(t, "", nil, "search", "-ns", "lea", "-k", "2", out, pkg, "Wo trinkt Lea Kaffee?")
		if code != 0 || strings.Count(stdout, "\n") != 2 || !strings.Contains(stdout, "lea/m") {
			t.Fatalf("search %v: %d %q %q", flags, code, stdout, errOut)
		}
		if !strings.Contains(stdout, "wann=2026-11-27T08:00:00Z") && strings.Contains(stdout, "lea/m1") {
			t.Errorf("metadata not shown: %q", stdout)
		}
		code, stdout, errOut = runCLI(t, "", nil, "inspect", out)
		if code != 0 || !strings.Contains(stdout, "total      3 entries in 2 namespaces") || !strings.Contains(stdout, "gopher-embed/tiny-wordpiece") {
			t.Fatalf("inspect %v: %d %q %q", flags, code, stdout, errOut)
		}
	}
	// Another model cannot search the index (LP-5).
	out := filepath.Join(t.TempDir(), "idx")
	runCLI(t, docsJSONL, nil, "index", pkg, out)
	other := filepath.Join(testcorpus.TinyModelDir(), "xlmr")
	if code, _, errOut := runCLI(t, "", nil, "search", out, other, "x"); code != 1 || !strings.Contains(errOut, "model ID") {
		t.Errorf("other model: %d %s", code, errOut)
	}
	for name, input := range map[string]string{
		"json":   "{",
		"array":  `{"namespace":"a","id":"1","text":"x","meta":{"a":[1]}}`,
		"object": `{"namespace":"a","id":"1","text":"x","meta":{"a":{"x":1}}}`,
		"time":   `{"namespace":"a","id":"1","text":"x","meta":{"a":{"time":"gestern"}}}`,
		"null":   `{"namespace":"a","id":"1","text":"x","meta":{"a":null}}`,
		"no id":  `{"namespace":"a","text":"x"}`,
	} {
		if code, _, _ := runCLI(t, input, nil, "index", pkg, filepath.Join(t.TempDir(), "x")); code != 1 {
			t.Errorf("%s: exit %d", name, code)
		}
	}
	for _, args := range [][]string{{"index", pkg}, {"search", out, pkg}, {"inspect"}} {
		if code, _, _ := runCLI(t, "", nil, args...); code != 2 {
			t.Errorf("%v: missing argument accepted", args)
		}
	}
	if code, _, _ := runCLI(t, "", nil, "inspect", filepath.Join(t.TempDir(), "none")); code != 1 {
		t.Error("inspect of missing index")
	}
}
