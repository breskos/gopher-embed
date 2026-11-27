package embed

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ManifestFile is the name of the manifest in a model package.
const ManifestFile = "manifest.json"

// ManifestFormat is the current version of the manifest format.
const ManifestFormat = 1

// Manifest describes a model package (API-010, API-011). It is written by
// `gopher-embed fetch` and checked by Load.
type Manifest struct {
	Format int `json:"format"`
	// ID identifies the model, its revision and quantization, e.g.
	// "intfloat/multilingual-e5-small@614241f…/float32". Vectors and indexes
	// carry it so that vectors of different models are never mixed (LP-5,
	// API-013).
	ID           string            `json:"id"`
	Source       Source            `json:"source"`
	Architecture string            `json:"architecture"`
	Dimension    int               `json:"dimension"`
	MaxTokens    int               `json:"max_tokens"`
	Pooling      string            `json:"pooling"`
	Normalize    bool              `json:"normalize"`
	Prefixes     map[string]string `json:"prefixes,omitempty"`
	Quantization string            `json:"quantization"`
	License      string            `json:"license,omitempty"`
	// Files maps every file of the package (relative path, "/" separated)
	// to its SHA-256 checksum in hex (API-012).
	Files map[string]string `json:"files"`
}

// Source is where a model package came from.
type Source struct {
	Repo     string `json:"repo"`
	Revision string `json:"revision"`
	URL      string `json:"url,omitempty"`
}

// ModelID builds the model ID of a manifest from source and quantization.
func ModelID(repo, revision, quantization string) string {
	return repo + "@" + revision + "/" + quantization
}

// ReadManifest reads manifest.json from a package directory.
func ReadManifest(dir string) (Manifest, error) {
	var m Manifest
	data, err := os.ReadFile(filepath.Join(dir, ManifestFile))
	if err != nil {
		return m, err
	}
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return m, fmt.Errorf("%w: %s: %v", ErrCorruptFile, ManifestFile, err)
	}
	if m.Format != ManifestFormat {
		return m, fmt.Errorf("%w: manifest format %d (supported: %d)", ErrCorruptFile, m.Format, ManifestFormat)
	}
	if m.ID == "" || m.Dimension <= 0 || len(m.Files) == 0 {
		return m, fmt.Errorf("%w: %s lacks id, dimension or files", ErrCorruptFile, ManifestFile)
	}
	return m, nil
}

// WriteManifest writes m as manifest.json into dir, with sorted keys and
// indentation so that equal manifests give equal files.
func WriteManifest(dir string, m Manifest) error {
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, ManifestFile), append(data, '\n'), 0o644)
}

// HashFile returns the SHA-256 checksum of a file in hex.
func HashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// VerifyFiles checks the checksum of every file listed in the manifest
// (API-012). Files outside the package directory are rejected.
func (m Manifest) VerifyFiles(dir string) error {
	names := make([]string, 0, len(m.Files))
	for name := range m.Files {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		if !filepath.IsLocal(filepath.FromSlash(name)) {
			return fmt.Errorf("%w: manifest lists file outside the package: %q", ErrCorruptFile, name)
		}
		got, err := HashFile(filepath.Join(dir, filepath.FromSlash(name)))
		if err != nil {
			return fmt.Errorf("%w: %v", ErrCorruptFile, err)
		}
		if got != m.Files[name] {
			return fmt.Errorf("%w: checksum of %s is %s, manifest says %s", ErrCorruptFile, name, got, m.Files[name])
		}
	}
	return nil
}
