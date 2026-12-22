package fetch

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// hub answers every model info request with info and serves files.
func hub(t *testing.T, info string, files map[string]string) Client {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			fmt.Fprint(w, info)
			return
		}
		_, name, _ := strings.Cut(r.URL.Path, "/resolve/"+testSHA+"/")
		body, ok := files[name]
		if !ok || r.UserAgent() != "test" {
			http.NotFound(w, r)
			return
		}
		fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return Client{Endpoint: srv.URL + "/", UserAgent: "test"}
}

func info(files ...string) string {
	var s []string
	for _, f := range files {
		s = append(s, fmt.Sprintf(`{"rfilename":%q}`, f))
	}
	return fmt.Sprintf(`{"sha":%q,"siblings":[%s]}`, testSHA, strings.Join(s, ","))
}

// A BERT vocabulary comes with its tokenizer_config.json, and progress names
// every file and the license.
func TestPackageVocabAndProgress(t *testing.T) {
	c := hub(t, info("config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json", "pytorch_model.bin"),
		map[string]string{
			"config.json": "{}", "vocab.txt": strings.Repeat("a\n", 1000), "tokenizer_config.json": "{}",
			"model.safetensors": strings.Repeat("x", 2<<20),
		})
	var out bytes.Buffer
	dir := t.TempDir()
	m, err := Package(context.Background(), c, "acme/bert", "main", dir, &out)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Files) != 4 || m.Files["tokenizer_config.json"] != 2 {
		t.Errorf("files %v", m.Files)
	}
	for _, want := range []string{"license unknown", "vocab.txt", "2.0 MB", "2.0 KB", "2 B"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("progress has no %q:\n%s", want, out.String())
		}
	}
}

// Every failure is an error, and no marker is left that would make Ensure
// accept the directory.
func TestPackageErrors(t *testing.T) {
	for name, c := range map[string]struct {
		info  string
		files map[string]string
		want  string
	}{
		"no safetensors": {info("config.json", "tokenizer.json"), nil, "only safetensors"},
		"no tokenizer":   {info("config.json", "model.safetensors"), nil, "no tokenizer"},
		"broken info":    {"{", nil, "model info"},
		"no commit":      {"{}", nil, "no commit hash"},
		"missing file":   {info("config.json", "model.safetensors", "tokenizer.json"), map[string]string{"config.json": "{}"}, "404"},
	} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			err := Ensure(context.Background(), hub(t, c.info, c.files), "acme/m", testSHA, dir, nil)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("got %v, want an error with %q", err, c.want)
			}
			if _, err := os.Stat(filepath.Join(dir, MarkerFile)); err == nil {
				t.Error("marker written after a failure")
			}
		})
	}
	if _, err := Package(context.Background(), Client{}, "bad", "main", t.TempDir(), nil); err == nil {
		t.Error("invalid repository accepted")
	}
	if err := Ensure(context.Background(), Client{}, "bad", testSHA, t.TempDir(), nil); err == nil {
		t.Error("invalid repository accepted by Ensure")
	}
}

// A truncated download fails and leaves no partial file behind.
func TestTruncatedDownload(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			fmt.Fprint(w, info("config.json", "model.safetensors", "tokenizer.json"))
			return
		}
		w.Header().Set("Content-Length", "100")
		fmt.Fprint(w, "short")
	}))
	defer srv.Close()
	dir := t.TempDir()
	if err := Ensure(context.Background(), Client{Endpoint: srv.URL}, "acme/m", testSHA, dir, nil); err == nil {
		t.Fatal("truncated download accepted")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Errorf("files left behind: %v", entries)
	}
}

func TestDefaults(t *testing.T) {
	if got := (Client{}).endpoint(); got != DefaultEndpoint {
		t.Errorf("endpoint %q", got)
	}
	if isCommit(strings.Repeat("g", 40)) {
		t.Error("non-hex commit accepted")
	}
	var m modelInfo
	m.CardData.License = "mit"
	if m.license() != "mit" {
		t.Errorf("license %q", m.license())
	}
}
