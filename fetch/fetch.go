// Package fetch downloads model packages from the Hugging Face Hub (API-020,
// ENC-030) and keeps them at a pinned commit.
//
// It uses only the standard library. Package downloads the files of a model
// at a branch, tag or commit. Ensure is the call for applications: it
// downloads only when the directory does not hold the pinned commit yet, so
// a start-up can call it every time. The callers decide what to do with the
// files; package embed creates the manifest of an embedding model.
package fetch

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/breskos/gopher-embed/tokenize"
)

// MarkerFile is written into a package directory after a complete download.
// It records the repository, the commit and the size of every file, so Ensure
// can check a directory without downloading again.
const MarkerFile = "fetch.json"

var (
	requiredFiles  = []string{"config.json", "model.safetensors"}
	tokenizerFiles = []string{tokenize.TokenizerJSON, tokenize.SentencePiece, tokenize.VocabTxt}
	optionalFiles  = []string{
		"modules.json", "sentence_bert_config.json", "config_sentence_transformers.json",
		"1_Pooling/config.json", "LICENSE",
	}
)

// DefaultEndpoint is the Hugging Face Hub.
const DefaultEndpoint = "https://huggingface.co"

// Client talks to a Hub endpoint. The zero value uses DefaultEndpoint,
// http.DefaultClient and no custom User-Agent.
type Client struct {
	Endpoint  string
	HTTP      *http.Client
	UserAgent string
}

// Marker is the content of MarkerFile.
type Marker struct {
	Repo    string           `json:"repo"`
	SHA     string           `json:"sha"`
	License string           `json:"license,omitempty"`
	Files   map[string]int64 `json:"files"`
}

// Package downloads the files of repo at rev (a branch, tag or commit) into
// dir and writes MarkerFile. It returns the marker with the resolved commit.
// progress, if not nil, receives one line per file.
func Package(ctx context.Context, c Client, repo, rev, dir string, progress io.Writer) (Marker, error) {
	if err := checkRepo(repo); err != nil {
		return Marker{}, err
	}
	info, err := c.modelInfo(ctx, repo, rev)
	if err != nil {
		return Marker{}, err
	}
	if progress != nil {
		fmt.Fprintf(progress, "%s@%s (license %s)\n", repo, info.SHA, orUnknown(info.license()))
	}
	available := map[string]bool{}
	for _, s := range info.Siblings {
		available[s.Name] = true
	}
	for _, f := range requiredFiles {
		if !available[f] {
			return Marker{}, fmt.Errorf("fetch: %s has no %s; only safetensors models are supported", repo, f)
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
		return Marker{}, fmt.Errorf("fetch: %s has no tokenizer (%s)", repo, strings.Join(tokenizerFiles, ", "))
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return Marker{}, err
	}
	m := Marker{Repo: repo, SHA: info.SHA, License: info.license(), Files: map[string]int64{}}
	for _, f := range append(files, optionalFiles...) {
		if !available[f] {
			continue
		}
		n, err := c.download(ctx, repo, info.SHA, f, filepath.Join(dir, filepath.FromSlash(f)))
		if err != nil {
			return Marker{}, err
		}
		m.Files[f] = n
		if progress != nil {
			fmt.Fprintf(progress, "  %-36s %10s\n", f, humanBytes(n))
		}
	}
	if err := writeMarker(dir, m); err != nil {
		return Marker{}, err
	}
	return m, nil
}

// Ensure makes sure dir holds the files of repo at the commit sha. If dir
// already has them (checked against MarkerFile and the file sizes), nothing is
// downloaded. Otherwise the package is downloaded. sha must be a full commit
// hash, so the result never changes under the caller (reproducibility).
func Ensure(ctx context.Context, c Client, repo, sha, dir string, progress io.Writer) error {
	if err := checkRepo(repo); err != nil {
		return err
	}
	if !isCommit(sha) {
		return fmt.Errorf("fetch: revision %q is not a full commit hash", sha)
	}
	if present(dir, repo, sha) {
		return nil
	}
	m, err := Package(ctx, c, repo, sha, dir, progress)
	if err != nil {
		return err
	}
	if m.SHA != sha {
		return fmt.Errorf("fetch: %s resolved to %s, want %s", repo, m.SHA, sha)
	}
	return nil
}

// present reports whether dir holds a complete package of repo at sha.
func present(dir, repo, sha string) bool {
	data, err := os.ReadFile(filepath.Join(dir, MarkerFile))
	if err != nil {
		return false
	}
	var m Marker
	if json.Unmarshal(data, &m) != nil || m.Repo != repo || m.SHA != sha {
		return false
	}
	for f, size := range m.Files {
		st, err := os.Stat(filepath.Join(dir, filepath.FromSlash(f)))
		if err != nil || !st.Mode().IsRegular() || st.Size() != size {
			return false
		}
	}
	return len(m.Files) > 0
}

func writeMarker(dir string, m Marker) error {
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, MarkerFile), append(data, '\n'), 0o644)
}

func checkRepo(repo string) error {
	if strings.Count(repo, "/") != 1 || strings.ContainsAny(repo, " ?#\\") || strings.Contains(repo, "..") {
		return fmt.Errorf("fetch: invalid repository %q, want owner/name", repo)
	}
	return nil
}

func isCommit(s string) bool {
	if len(s) != 40 {
		return false
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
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

func (c Client) endpoint() string {
	e := strings.TrimRight(c.Endpoint, "/")
	if e == "" {
		return DefaultEndpoint
	}
	return e
}

func (c Client) get(ctx context.Context, u string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	if c.UserAgent != "" {
		req.Header.Set("User-Agent", c.UserAgent)
	}
	h := c.HTTP
	if h == nil {
		h = http.DefaultClient
	}
	resp, err := h.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("fetch: GET %s: %s", u, resp.Status)
	}
	return resp, nil
}

func (c Client) modelInfo(ctx context.Context, repo, rev string) (modelInfo, error) {
	var info modelInfo
	resp, err := c.get(ctx, c.endpoint()+"/api/models/"+repo+"/revision/"+url.PathEscape(rev))
	if err != nil {
		return info, err
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<20)).Decode(&info); err != nil {
		return info, fmt.Errorf("fetch: model info: %w", err)
	}
	if len(info.SHA) < 7 {
		return info, fmt.Errorf("fetch: model info has no commit hash")
	}
	return info, nil
}

// download writes a file atomically: into a temporary file next to the
// target, renamed when complete.
func (c Client) download(ctx context.Context, repo, sha, file, dst string) (int64, error) {
	resp, err := c.get(ctx, c.endpoint()+"/"+repo+"/resolve/"+sha+"/"+file)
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
		return 0, fmt.Errorf("fetch: download %s: %w", file, err)
	}
	return n, nil
}

func orUnknown(s string) string {
	if s == "" {
		return "unknown"
	}
	return s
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
