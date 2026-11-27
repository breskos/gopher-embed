package index_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/index"
	"github.com/breskos/gopher-embed/internal/testcorpus"
)

func docs(n int) iter.Seq[index.Document] {
	return func(yield func(index.Document) bool) {
		for i := range n {
			ns := []string{"lea", "jonas"}[i%2]
			d := index.Document{Namespace: ns, ID: fmt.Sprint(i), Text: fmt.Sprintf("Erinnerung %d: Lea trinkt Kaffee im Café Krone.", i),
				Meta: index.Metadata{"i": index.Int(int64(i))}}
			if !yield(d) {
				return
			}
		}
	}
}

// IDX-043, LP-5: an index rebuilt from the same documents with the same
// model finds the same entries with the same scores.
func TestRebuild(t *testing.T) {
	m, err := embed.Load(filepath.Join(testcorpus.TinyModelDir(), "wordpiece"))
	if err != nil {
		t.Fatal(err)
	}
	var progress []int
	a, err := index.Rebuild(context.Background(), m, docs(150), index.RebuildOptions{BatchSize: 40, Progress: func(d int) { progress = append(progress, d) }})
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(progress) != "[40 80 120 150]" {
		t.Errorf("progress %v", progress)
	}
	if a.ModelID() != m.ModelID() || a.Len("lea") != 75 || a.Len("jonas") != 75 {
		t.Errorf("model %q, sizes %d/%d", a.ModelID(), a.Len("lea"), a.Len("jonas"))
	}
	b, err := index.Rebuild(context.Background(), m, docs(150), index.RebuildOptions{})
	if err != nil {
		t.Fatal(err)
	}
	q, _ := m.EmbedOne(context.Background(), "Wo trinkt Lea Kaffee?", embed.Query)
	query := index.Query{Vector: q, Namespaces: []string{"lea", "jonas"}, K: 5, ModelID: m.ModelID()}
	ha, _ := a.Search(query)
	hb, _ := b.Search(query)
	for i := range ha {
		if ha[i].ID != hb[i].ID || ha[i].Score != hb[i].Score {
			t.Fatalf("rebuilds differ: %v vs %v", ha[i], hb[i])
		}
	}
}

type failing struct{ dim int }

func (f failing) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) > 2 {
		return nil, errors.New("encoder down")
	}
	return make([][]float32, 1), nil
}
func (failing) ModelID() string { return "m" }
func (f failing) Dim() int      { return f.dim }

func TestRebuildErrors(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := index.Rebuild(ctx, failing{4}, docs(3), index.RebuildOptions{}); !errors.Is(err, context.Canceled) {
		t.Errorf("cancel: %v", err)
	}
	if _, err := index.Rebuild(context.Background(), failing{4}, docs(3), index.RebuildOptions{}); err == nil {
		t.Error("encoder error ignored")
	}
	if _, err := index.Rebuild(context.Background(), failing{4}, docs(2), index.RebuildOptions{}); err == nil {
		t.Error("wrong vector count ignored")
	}
	if _, err := index.Rebuild(context.Background(), failing{0}, docs(2), index.RebuildOptions{}); !errors.Is(err, index.ErrInvalid) {
		t.Errorf("invalid dimension: %v", err)
	}
}
