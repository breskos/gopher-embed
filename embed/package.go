package embed

import (
	"fmt"
	"io/fs"
	"path/filepath"
	"strings"

	"github.com/breskos/gopher-embed/encoder"
)

// CreateManifest builds the manifest for a model package directory that
// already contains the model files (config.json, model.safetensors,
// tokenizer.json and the sentence-transformers files) and writes it. The
// model is loaded once to read dimension, pooling, normalization and the
// maximum length, so a package with a manifest is known to load.
// Checksums cover every file in dir except the manifest itself.
func CreateManifest(dir string, src Source, prefixes map[string]string, license string) (Manifest, error) {
	enc, err := encoder.Load(dir)
	if err != nil {
		return Manifest{}, err
	}
	m := Manifest{
		Format:       ManifestFormat,
		ID:           ModelID(src.Repo, src.Revision, enc.Quantization()),
		Source:       src,
		Architecture: enc.Config().Architecture.String(),
		Dimension:    enc.Dim(),
		MaxTokens:    enc.MaxTokens(),
		Pooling:      enc.Pooling().String(),
		Normalize:    enc.Normalized(),
		Prefixes:     prefixes,
		Quantization: enc.Quantization(),
		License:      license,
		Files:        map[string]string{},
	}
	err = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if rel == ManifestFile || strings.HasPrefix(filepath.Base(rel), ".") {
			return nil
		}
		sum, err := HashFile(path)
		if err != nil {
			return err
		}
		m.Files[rel] = sum
		return nil
	})
	if err != nil {
		return Manifest{}, fmt.Errorf("embed: hashing package files: %w", err)
	}
	if err := WriteManifest(dir, m); err != nil {
		return Manifest{}, err
	}
	return m, nil
}
