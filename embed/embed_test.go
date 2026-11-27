package embed

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/vec"
)

var ctx = context.Background()

func tinyDir(name string) string { return filepath.Join(testcorpus.TinyModelDir(), name) }

// copyPackage copies the model files of a tiny model (not its manifest)
// into a temporary directory.
func copyPackage(t *testing.T, name string) string {
	t.Helper()
	dst := t.TempDir()
	for _, f := range []string{"config.json", "model.safetensors", "tokenizer.json", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json"} {
		data, err := os.ReadFile(filepath.Join(tinyDir(name), f))
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dst, filepath.FromSlash(f))
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dst
}

func corpusTexts(t *testing.T) ([]string, []string) {
	t.Helper()
	cases, err := testcorpus.Corpus()
	if err != nil {
		t.Fatal(err)
	}
	var ids, texts []string
	for _, c := range cases {
		b, _ := c.Bytes()
		ids = append(ids, c.ID)
		texts = append(texts, string(b))
	}
	return ids, texts
}

// API-001, ENC-050: the checked-in tiny packages give the reference vectors
// through the high-level API (prefix, stripping, truncation, batching).
func TestTinyPackagesMatchReference(t *testing.T) {
	for _, name := range []string{"wordpiece", "xlmr"} {
		t.Run(name, func(t *testing.T) {
			m, err := Load(tinyDir(name), WithMaxBatchTokens(300))
			if err != nil {
				t.Fatal(err)
			}
			ids, texts := corpusTexts(t)
			got, err := m.Embed(ctx, texts, Passage)
			if err != nil {
				t.Fatal(err)
			}
			_, want, err := testcorpus.EmbedReference(filepath.Join(tinyDir(name), "reference"))
			if err != nil {
				t.Fatal(err)
			}
			for i := range want {
				for k := range want[i] {
					if d := math.Abs(float64(got[i][k] - want[i][k])); d > 1e-4 {
						t.Fatalf("%s[%d]: |Δ| = %g", ids[i], k, d)
					}
				}
			}
		})
	}
}

// API-002, API-004
func TestEmbedderInterface(t *testing.T) {
	a, err := Load(tinyDir("wordpiece"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := Load(tinyDir("xlmr"))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range []Embedder{a, b} {
		v, err := e.Embed(ctx, []string{"Lea"}, Query)
		if err != nil || len(v[0]) != e.Dim() || e.ModelID() == "" || e.MaxTokens() <= 0 {
			t.Errorf("%s: %v, dim %d", e.ModelID(), err, len(v[0]))
		}
	}
	if a.ModelID() == b.ModelID() {
		t.Error("two models share an ID")
	}
	if a.Manifest().Dimension != 32 || a.Tokenizer() == nil {
		t.Error("accessors")
	}
}

// ENC-030, ENC-031: the package decides the prefix of every role.
func TestRolesAndPrefixes(t *testing.T) {
	dir := copyPackage(t, "wordpiece")
	if _, err := CreateManifest(dir, Source{Repo: "t/x", Revision: "r"}, map[string]string{"query": "Frage: ", "passage": "Text: ", "instruct": "Anweisung: "}, ""); err != nil {
		t.Fatal(err)
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	enc, err := encoder.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	text := "  Lea trinkt Kaffee.  "
	for role, prefix := range map[Role]string{Query: "Frage: ", Passage: "Text: ", Role("instruct"): "Anweisung: "} {
		got, err := m.EmbedOne(ctx, text, role)
		if err != nil {
			t.Fatal(err)
		}
		e := m.Tokenizer().Encode(strings.TrimSpace(prefix + text))
		want, err := enc.Embed(ctx, []encoder.Input{{IDs: e.IDs, TypeIDs: e.TypeIDs}})
		if err != nil {
			t.Fatal(err)
		}
		for k := range want[0] {
			if math.Float32bits(got[k]) != math.Float32bits(want[0][k]) {
				t.Fatalf("role %s: embedding differs from prefix %q + text", role, prefix)
			}
		}
	}
	if _, err := m.Embed(ctx, []string{"x"}, Role("summary")); !errors.Is(err, ErrUnknownRole) {
		t.Errorf("unknown role: %v", err)
	}
	if _, err := m.EmbedChunks(ctx, "x", Role("summary")); !errors.Is(err, ErrUnknownRole) {
		t.Errorf("unknown role in EmbedChunks: %v", err)
	}
}

// API-012, API-013: damaged packages and mismatching manifests are refused.
func TestLoadChecks(t *testing.T) {
	fresh := func() (string, Manifest) {
		dir := copyPackage(t, "wordpiece")
		m, err := CreateManifest(dir, Source{Repo: "t/x", Revision: "r"}, nil, "mit")
		if err != nil {
			t.Fatal(err)
		}
		return dir, m
	}
	dir, _ := fresh()
	os.WriteFile(filepath.Join(dir, "modules.json"), []byte(`[]`), 0o644)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) || !strings.Contains(err.Error(), "checksum of modules.json") {
		t.Errorf("changed file: %v", err)
	}

	for name, edit := range map[string]func(*Manifest){
		"dimension":    func(m *Manifest) { m.Dimension = 384 },
		"max tokens":   func(m *Manifest) { m.MaxTokens = 512 },
		"pooling":      func(m *Manifest) { m.Pooling = "cls" },
		"normalize":    func(m *Manifest) { m.Normalize = true },
		"architecture": func(m *Manifest) { m.Architecture = "xlm-roberta" },
	} {
		dir, m := fresh()
		edit(&m)
		if err := WriteManifest(dir, m); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(dir); !errors.Is(err, ErrModelMismatch) {
			t.Errorf("%s: %v", name, err)
		}
	}

	dir, m := fresh()
	m.Files["../outside"] = "00"
	WriteManifest(dir, m)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) || !strings.Contains(err.Error(), "outside") {
		t.Errorf("path outside package: %v", err)
	}
	dir, m = fresh()
	m.Files["missing.bin"] = "00"
	WriteManifest(dir, m)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("missing file: %v", err)
	}
	for name, content := range map[string]string{
		"unknown field": `{"format":1,"id":"x","dimension":1,"files":{"a":"b"},"extra":1}`,
		"format":        `{"format":2,"id":"x","dimension":1,"files":{"a":"b"}}`,
		"incomplete":    `{"format":1,"id":"","dimension":1,"files":{"a":"b"}}`,
	} {
		dir, _ := fresh()
		os.WriteFile(filepath.Join(dir, ManifestFile), []byte(content), 0o644)
		if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Load(t.TempDir()); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("no manifest: %v", err)
	}
	dir, _ = fresh()
	if _, err := Load(dir, WithLongText(LongText{Chunk: true, Size: 10, Overlap: 10})); err == nil {
		t.Error("overlap >= size accepted")
	}
	if _, err := CreateManifest(t.TempDir(), Source{}, nil, ""); err == nil {
		t.Error("manifest for empty directory")
	}
}

// ENC-027: long texts are truncated by default or split into overlapping
// windows that map back to the original text.
func TestLongText(t *testing.T) {
	long := strings.Repeat("Lea trinkt Kaffee im Café Krone und erzählt Jonas von ihrem Tag. ", 40)
	trunc, err := Load(tinyDir("wordpiece"))
	if err != nil {
		t.Fatal(err)
	}
	chunked, err := Load(tinyDir("wordpiece"), WithLongText(LongText{Chunk: true, Size: 50, Overlap: 10}))
	if err != nil {
		t.Fatal(err)
	}
	chunks, err := chunked.EmbedChunks(ctx, long, Passage)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 5 {
		t.Fatalf("%d chunks", len(chunks))
	}
	for i, c := range chunks {
		if c.Tokens > 50 || c.Text != long[c.Start:c.End] || len(c.Embedding) != 32 {
			t.Errorf("chunk %d: %d tokens, text ok %v", i, c.Tokens, c.Text == long[c.Start:c.End])
		}
		if i > 0 && c.Start >= chunks[i-1].End {
			t.Errorf("chunk %d does not overlap the previous one", i)
		}
	}
	if chunks[len(chunks)-1].End != len(strings.TrimRight(long, " ")) {
		t.Errorf("last chunk ends at %d of %d", chunks[len(chunks)-1].End, len(long))
	}
	avg, err := chunked.EmbedOne(ctx, long, Passage)
	if err != nil {
		t.Fatal(err)
	}
	cut, err := trunc.EmbedOne(ctx, long, Passage)
	if err != nil {
		t.Fatal(err)
	}
	if vec.Cosine(avg, cut) > 0.99999 {
		t.Error("chunked and truncated embeddings are identical")
	}
	// Short texts give one chunk equal to the normal embedding.
	short, err := chunked.EmbedChunks(ctx, "Lea trinkt Kaffee.", Passage)
	if err != nil {
		t.Fatal(err)
	}
	plain, _ := trunc.EmbedOne(ctx, "Lea trinkt Kaffee.", Passage)
	if len(short) != 1 || vec.Cosine(short[0].Embedding, plain) < 0.999999 {
		t.Errorf("short text: %d chunks", len(short))
	}
	// Normalizing models get a normalized average.
	x, err := Load(tinyDir("xlmr"), WithLongText(LongText{Chunk: true, Size: 20, Overlap: 5}))
	if err != nil {
		t.Fatal(err)
	}
	v, err := x.EmbedOne(ctx, long, Passage)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(vec.Norm(v))-1) > 1e-5 {
		t.Errorf("average not normalized: %v", vec.Norm(v))
	}
}

// ENC-020, ENC-023: batching by token budget does not change results.
func TestBatchingInvariance(t *testing.T) {
	_, texts := corpusTexts(t)
	a, _ := Load(tinyDir("wordpiece"))
	b, _ := Load(tinyDir("wordpiece"), WithMaxBatchTokens(1), WithWorkers(1))
	va, err := a.Embed(ctx, texts, Passage)
	if err != nil {
		t.Fatal(err)
	}
	vb, err := b.Embed(ctx, texts, Passage)
	if err != nil {
		t.Fatal(err)
	}
	for i := range va {
		for k := range va[i] {
			if math.Float32bits(va[i][k]) != math.Float32bits(vb[i][k]) {
				t.Fatalf("text %d differs with other batching", i)
			}
		}
	}
	c, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := a.Embed(c, texts, Passage); !errors.Is(err, context.Canceled) {
		t.Errorf("cancel: %v", err)
	}
}

// API-005: silent by default, logs with a logger.
func TestLogger(t *testing.T) {
	var buf bytes.Buffer
	if _, err := Load(tinyDir("wordpiece"), WithLogger(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})))); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "model loaded") {
		t.Errorf("log: %q", buf.String())
	}
}

// ENC-053: German plausibility. Every query must be closer to its similar
// sentence than to the dissimilar one, using the role prefixes of the model.
func TestGermanQualityCandidateModels(t *testing.T) {
	triples, err := testcorpus.Similarity()
	if err != nil {
		t.Fatal(err)
	}
	prefixes := map[string]map[string]string{
		"multilingual-e5-small": {"query": "query: ", "passage": "passage: "},
	}
	for _, cm := range testcorpus.CandidateModels {
		t.Run(cm.Slug, func(t *testing.T) {
			model := cm.File("model.safetensors")
			if model == "" {
				testcorpus.SkipOrFail(t, "model files of %s not in the Hugging Face cache", cm.Repo)
			}
			// Build a package from symlinks to the cached files.
			dir := t.TempDir()
			for _, f := range []string{"config.json", "model.safetensors", "tokenizer.json", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json"} {
				src := filepath.Join(filepath.Dir(model), filepath.FromSlash(f))
				dst := filepath.Join(dir, filepath.FromSlash(f))
				os.MkdirAll(filepath.Dir(dst), 0o755)
				if err := os.Symlink(src, dst); err != nil {
					t.Skipf("symlinks not available: %v", err)
				}
			}
			if _, err := CreateManifest(dir, Source{Repo: cm.Repo, Revision: cm.Revision}, prefixes[cm.Slug], ""); err != nil {
				t.Fatal(err)
			}
			m, err := Load(dir)
			if err != nil {
				t.Fatal(err)
			}
			var queries, docs []string
			for _, tr := range triples {
				queries = append(queries, tr.Query)
				docs = append(docs, tr.Similar, tr.Dissimilar)
			}
			q, err := m.Embed(ctx, queries, Query)
			if err != nil {
				t.Fatal(err)
			}
			d, err := m.Embed(ctx, docs, Passage)
			if err != nil {
				t.Fatal(err)
			}
			correct := 0
			for i, tr := range triples {
				sim, dis := vec.Cosine(q[i], d[2*i]), vec.Cosine(q[i], d[2*i+1])
				if sim > dis {
					correct++
				} else {
					t.Errorf("%s: similar %.3f <= dissimilar %.3f", tr.ID, sim, dis)
				}
			}
			t.Logf("%d of %d triples ranked correctly", correct, len(triples))
		})
	}
}
