package fetch

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

const testSHA = "0123456789abcdef0123456789abcdef01234567"

// fakeHub serves one model with config.json, model.safetensors and
// tokenizer.json. It counts file downloads.
func fakeHub(t *testing.T, downloads *atomic.Int64) *httptest.Server {
	t.Helper()
	files := map[string]string{
		"config.json":       `{"model_type":"xlm-roberta"}`,
		"model.safetensors": "weights",
		"tokenizer.json":    "{}",
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/acme/rerank/revision/", func(w http.ResponseWriter, r *http.Request) {
		info := map[string]any{
			"sha":      testSHA,
			"tags":     []string{"license:apache-2.0"},
			"siblings": []map[string]string{},
		}
		var sibs []map[string]string
		for name := range files {
			sibs = append(sibs, map[string]string{"rfilename": name})
		}
		info["siblings"] = sibs
		json.NewEncoder(w).Encode(info)
	})
	mux.HandleFunc("/acme/rerank/resolve/"+testSHA+"/", func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/acme/rerank/resolve/"+testSHA+"/")
		body, ok := files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		downloads.Add(1)
		w.Write([]byte(body))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func TestPackageWritesFilesAndMarker(t *testing.T) {
	var n atomic.Int64
	srv := fakeHub(t, &n)
	dir := t.TempDir()
	m, err := Package(context.Background(), Client{Endpoint: srv.URL}, "acme/rerank", "main", dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	if m.SHA != testSHA || m.License != "apache-2.0" {
		t.Fatalf("marker %+v", m)
	}
	for _, f := range []string{"config.json", "model.safetensors", "tokenizer.json", MarkerFile} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Errorf("%s: %v", f, err)
		}
	}
	if n.Load() != 3 {
		t.Errorf("downloads %d, want 3", n.Load())
	}
}

// Ensure downloads once, does nothing when the pinned commit is present, and
// downloads again when a file is missing.
func TestEnsure(t *testing.T) {
	var n atomic.Int64
	srv := fakeHub(t, &n)
	c := Client{Endpoint: srv.URL}
	dir := filepath.Join(t.TempDir(), "rerank")
	ctx := context.Background()

	if err := Ensure(ctx, c, "acme/rerank", testSHA, dir, nil); err != nil {
		t.Fatal(err)
	}
	if n.Load() != 3 {
		t.Fatalf("first Ensure: downloads %d, want 3", n.Load())
	}
	if err := Ensure(ctx, c, "acme/rerank", testSHA, dir, nil); err != nil {
		t.Fatal(err)
	}
	if n.Load() != 3 {
		t.Fatalf("second Ensure downloaded again: %d", n.Load())
	}
	if err := os.Remove(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
	if err := Ensure(ctx, c, "acme/rerank", testSHA, dir, nil); err != nil {
		t.Fatal(err)
	}
	// An incomplete package is downloaded again as a whole (3 files more).
	if n.Load() != 6 {
		t.Fatalf("Ensure after a removed file: downloads %d, want 6", n.Load())
	}
}

func TestEnsureRejectsMovingRevision(t *testing.T) {
	var n atomic.Int64
	srv := fakeHub(t, &n)
	err := Ensure(context.Background(), Client{Endpoint: srv.URL}, "acme/rerank", "main", t.TempDir(), nil)
	if err == nil || !strings.Contains(err.Error(), "not a full commit hash") {
		t.Fatalf("got %v", err)
	}
	if n.Load() != 0 {
		t.Fatal("downloaded for a moving revision")
	}
}

func TestInvalidRepository(t *testing.T) {
	for _, repo := range []string{"", "one", "a/b/c", "a/../b", "a/b c"} {
		if err := checkRepo(repo); err == nil {
			t.Errorf("%q accepted", repo)
		}
	}
}
