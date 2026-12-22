package testcorpus

import (
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"testing"
)

func gz(t *testing.T, b []byte) string {
	t.Helper()
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	if _, err := w.Write(b); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "data.gz")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// RNK-001: the reranker references belong to the pinned models and are complete.
func TestRerankReferences(t *testing.T) {
	for _, m := range []Model{BGEReranker, MMARCOReranker} {
		meta, pairs, err := RerankReference(m.Slug)
		if err != nil {
			t.Fatal(err)
		}
		if meta.Model != m.Repo || meta.Revision != m.Revision {
			t.Errorf("%s: reference of %s@%s", m.Slug, meta.Model, meta.Revision)
		}
		if len(pairs) == 0 {
			t.Errorf("%s: no pairs", m.Slug)
		}
		for i, p := range pairs {
			if p.Query == "" || p.Passage == "" || len(p.IDs) == 0 || len(p.Logits) != meta.NumLabels {
				t.Errorf("%s: pair %d incomplete", m.Slug, i)
			}
		}
	}
	if _, _, err := RerankReference("does-not-exist"); err == nil {
		t.Error("missing reference accepted")
	}
}

// OFE-04: the NLI reference belongs to the pinned model and is complete.
func TestNLIReferences(t *testing.T) {
	meta, rows, err := NLIReference(NLIModel.Slug)
	if err != nil {
		t.Fatal(err)
	}
	if meta.Model != NLIModel.Repo || meta.Revision != NLIModel.Revision {
		t.Errorf("reference of %s@%s", meta.Model, meta.Revision)
	}
	if len(rows) == 0 || len(rows) != meta.Pairs {
		t.Errorf("%d rows, meta says %d", len(rows), meta.Pairs)
	}
	for i, r := range rows {
		if len(r.IDs) == 0 || len(r.Logits) != len(meta.Labels) {
			t.Fatalf("row %d incomplete", i)
		}
	}
	if _, _, err := NLIReference("does-not-exist"); err == nil {
		t.Error("missing reference accepted")
	}
}

func TestReadF32Gz(t *testing.T) {
	got, err := ReadF32Gz(gz(t, []byte{0, 0, 128, 63, 0, 0, 0, 192})) // 1, -2
	if err != nil || len(got) != 2 || got[0] != 1 || got[1] != -2 {
		t.Errorf("got %v, %v", got, err)
	}
	if _, err := ReadF32Gz(gz(t, []byte{1, 2, 3})); err == nil {
		t.Error("partial float accepted")
	}
	plain := filepath.Join(t.TempDir(), "plain")
	if err := os.WriteFile(plain, []byte("not gzip"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadF32Gz(plain); err == nil {
		t.Error("uncompressed file accepted")
	}
	if _, err := ReadF32Gz(plain + ".missing"); err == nil {
		t.Error("missing file accepted")
	}
}
