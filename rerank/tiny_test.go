package rerank

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/breskos/gopher-embed/fetch"
	"github.com/breskos/gopher-embed/stats"
)

// tinyReranker writes the tiny XLM-R model of the test corpus with a
// classification head of the given number of outputs to dir. The head has
// seeded random weights: the tests check structure and consistency, the
// numbers of the real models are checked in package encoder.
func tinyReranker(t *testing.T, dir string, labels int) {
	t.Helper()
	src := filepath.Join("..", "testdata", "tinymodel", "xlmr")
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(src, name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	write := func(name string, b []byte) {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	write("tokenizer.json", read("tokenizer.json"))

	var cfg map[string]any
	if err := json.Unmarshal(read("config.json"), &cfg); err != nil {
		t.Fatal(err)
	}
	names := map[string]string{}
	for i := range labels {
		names[string(rune('0'+i))] = "LABEL"
	}
	cfg["id2label"] = names
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	write("config.json", b)

	// safetensors: header length, JSON header, tensor data.
	st := read("model.safetensors")
	n := binary.LittleEndian.Uint64(st)
	var header map[string]any
	if err := json.Unmarshal(st[8:8+n], &header); err != nil {
		t.Fatal(err)
	}
	data := append([]byte(nil), st[8+n:]...)
	rng := rand.New(rand.NewPCG(1, 2))
	add := func(name string, shape ...int) {
		size := 1
		for _, d := range shape {
			size *= d
		}
		start := len(data)
		for range size {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(float32(rng.NormFloat64())))
		}
		header[name] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{start, len(data)}}
	}
	hidden := int(cfg["hidden_size"].(float64))
	add("classifier.dense.weight", hidden, hidden)
	add("classifier.dense.bias", hidden)
	add("classifier.out_proj.weight", labels, hidden)
	add("classifier.out_proj.bias", labels)
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	h = append(h, strings.Repeat(" ", (8-len(h)%8)%8)...)
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	write("model.safetensors", append(append(out, h...), data...))
}

// RNK-001: one score per passage in input order, equal alone and in any
// batch, also across the internal batch size.
func TestTinyScore(t *testing.T) {
	dir := t.TempDir()
	tinyReranker(t, dir, 1)
	r, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if r.Dir() != dir {
		t.Errorf("Dir = %q, want %q", r.Dir(), dir)
	}
	ctx := context.Background()
	const query = "Wo trinkt Lea Kaffee?"
	passages := []string{
		"Lea trinkt Kaffee im Café Krone.", "Der Bus fährt um acht.", "", "Kurz.",
		"Es regnet in Berlin.", "Jonas arbeitet in der Bäckerei.", "42", "Ein Hund läuft im Park.",
		"Die Bibliothek schließt um zwölf.",
		strings.Repeat("Ein langer Text, der gekürzt wird. ", 50),
	}
	if len(passages) <= batch {
		t.Fatal("test needs more passages than one batch")
	}
	stats.Reset()
	all, err := r.Score(ctx, query, passages)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != len(passages) {
		t.Fatalf("%d scores for %d passages", len(all), len(passages))
	}
	ops := stats.Snapshot().Ops
	if len(ops) != 1 || ops[0].Name != stats.OpRerank || ops[0].Items != uint64(len(passages)) {
		t.Errorf("recorded %+v, want one %s call with %d items", ops, stats.OpRerank, len(passages))
	}
	distinct := map[float32]bool{}
	for i, p := range passages {
		one, err := r.Score(ctx, query, []string{p})
		if err != nil {
			t.Fatal(err)
		}
		if one[0] != all[i] {
			t.Errorf("passage %d: alone %v, in the list %v", i, one[0], all[i])
		}
		distinct[all[i]] = true
	}
	if len(distinct) < 2 {
		t.Error("all passages have the same score")
	}
	if empty, err := r.Score(ctx, query, nil); err != nil || len(empty) != 0 {
		t.Errorf("empty list: %v, %v", empty, err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := r.Score(cancelled, query, passages); err == nil {
		t.Error("cancelled context accepted")
	}
}

// Setup does not touch the network when the pinned commit is present.
func TestSetupPresent(t *testing.T) {
	root := t.TempDir()
	m := models[Small]
	dir := filepath.Join(root, m.name)
	tinyReranker(t, dir, 1)
	marker := fetch.Marker{Repo: m.repo, SHA: m.sha, Files: map[string]int64{}}
	for _, f := range []string{"config.json", "model.safetensors", "tokenizer.json"} {
		st, err := os.Stat(filepath.Join(dir, f))
		if err != nil {
			t.Fatal(err)
		}
		marker.Files[f] = st.Size()
	}
	b, err := json.Marshal(marker)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, fetch.MarkerFile), b, 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // any request would fail
	r, err := Setup(ctx, root, Small)
	if err != nil {
		t.Fatal(err)
	}
	if r.Dir() != dir {
		t.Errorf("Dir = %q, want %q", r.Dir(), dir)
	}
	if _, err := Setup(ctx, root, Large); err == nil {
		t.Error("Setup of a missing model succeeded without a download")
	}
}

func TestLoadRejects(t *testing.T) {
	three := t.TempDir()
	tinyReranker(t, three, 3)
	noTokenizer := t.TempDir()
	tinyReranker(t, noTokenizer, 1)
	if err := os.Remove(filepath.Join(noTokenizer, "tokenizer.json")); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]struct{ dir, want string }{
		"empty directory": {t.TempDir(), "rerank: "},
		"no head":         {filepath.Join("..", "testdata", "tinymodel", "xlmr"), "no classification head"},
		"three outputs":   {three, "3 outputs"},
		"no tokenizer":    {noTokenizer, "tokenizer"},
	} {
		if _, err := Load(c.dir); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error with %q", name, err, c.want)
		}
	}
}

func TestUnknownSize(t *testing.T) {
	if _, _, err := Size(9).Repo(); err == nil {
		t.Error("unknown size has a repository")
	}
	if got := Size(9).String(); got != "Size(9)" {
		t.Errorf("String = %q", got)
	}
}

func TestMetrics(t *testing.T) {
	labels := []int{0, 1, 0}
	if got := ndcgAt10([]float32{1, 3, 2}, labels); got != 1 {
		t.Errorf("nDCG of a perfect order = %v", got)
	}
	if got := mrrAt10([]float32{3, 2, 1}, labels); !reflect.DeepEqual(got, 0.5) {
		t.Errorf("MRR with the hit in second place = %v", got)
	}
}
