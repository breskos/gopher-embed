package index

import (
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/breskos/gopher-embed/internal/fileformat"
)

// IDX-040 with mapping (ENC-013): a mapped load gives the same results as a
// copying load, for both storage types.
func TestLoadMappedSameResults(t *testing.T) {
	for _, opts := range []Options{
		{Dim: 32},
		{Dim: 32, Storage: Int8},
		{Dim: 32, Storage: Int8, KeepFloat: true},
	} {
		t.Run(fmt.Sprint(opts.Storage, opts.KeepFloat), func(t *testing.T) {
			r := rand.New(rand.NewPCG(5, 6))
			ix := newIndex(t, opts)
			var es []Entry
			for i := range 300 {
				es = append(es, Entry{ID: fmt.Sprintf("e%04d", i), Vector: randVec(r, 32), Meta: Metadata{"n": Int(int64(i))}})
			}
			if err := ix.Upsert("n", es...); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "a.gidx")
			if err := ix.Save(path); err != nil {
				t.Fatal(err)
			}
			copied, err := Load(path, LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			mapped, err := Load(path, LoadOptions{Map: true})
			if err != nil {
				t.Fatal(err)
			}
			q := Query{Vector: randVec(r, 32), Namespaces: []string{"n"}, K: 10}
			a, _ := copied.Search(q)
			b, _ := mapped.Search(q)
			if !reflect.DeepEqual(a, b) {
				t.Errorf("mapped results differ:\n%v\n%v", a, b)
			}
			// Changes after mapping copy the arrays; the mapped index keeps
			// working.
			if err := mapped.Upsert("n", Entry{ID: "new", Vector: randVec(r, 32)}); err != nil {
				t.Fatal(err)
			}
			if mapped.Len("n") != 301 {
				t.Errorf("Len after upsert = %d", mapped.Len("n"))
			}
		})
	}
}

// IDX-021 and IDX-040: a namespace above the threshold keeps its graph
// across save and load: the same links, the same answers. Files of such
// namespaces depend on the insertion history (ADR-010).
func TestLargeNamespaceKeepsGraph(t *testing.T) {
	opts := Options{Dim: 16, ApproximateFrom: 100, HNSW: HNSWOptions{M: 8, Seed: 4}}
	r := rand.New(rand.NewPCG(7, 8))
	var es []Entry
	for i := range 250 {
		es = append(es, Entry{ID: fmt.Sprintf("x%03d", i), Vector: randVec(r, 16)})
	}
	a := newIndex(t, opts)
	if err := a.Upsert("big", es...); err != nil {
		t.Fatal(err)
	}
	// Deletions and a replacement: the graph keeps the deleted positions.
	a.Delete("big", "x003", "x010")
	if err := a.Upsert("big", Entry{ID: "x001", Vector: randVec(r, 16)}); err != nil {
		t.Fatal(err)
	}
	if a.ns["big"].graph == nil {
		t.Fatal("no graph above the threshold")
	}
	path := filepath.Join(t.TempDir(), "a.gidx")
	if err := a.Save(path); err != nil {
		t.Fatal(err)
	}
	for _, mapped := range []bool{false, true} {
		loaded, err := Load(path, LoadOptions{Map: mapped})
		if err != nil {
			t.Fatal(err)
		}
		g := loaded.ns["big"].graph
		if g == nil {
			t.Fatal("graph not loaded")
		}
		if !sameLinks(g.links, a.ns["big"].graph.links) || !reflect.DeepEqual(g.level, a.ns["big"].graph.level) {
			t.Fatal("graph changed by save and load")
		}
		if loaded.Len("big") != a.Len("big") {
			t.Fatalf("Len %d, want %d", loaded.Len("big"), a.Len("big"))
		}
		q := Query{Vector: randVec(r, 16), Namespaces: []string{"big"}, K: 5}
		x, _ := a.Search(q)
		y, _ := loaded.Search(q)
		if !reflect.DeepEqual(x, y) {
			t.Errorf("search after load differs (mapped %v):\n%v\n%v", mapped, x, y)
		}
	}
}

// Damaged version 2 files are rejected, never a panic.
func TestLoadTruncatedV2(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 9))
	ix := newIndex(t, Options{Dim: 8, Storage: Int8})
	var es []Entry
	for i := range 40 {
		es = append(es, Entry{ID: fmt.Sprintf("t%02d", i), Vector: randVec(r, 8)})
	}
	if err := ix.Upsert("t", es...); err != nil {
		t.Fatal(err)
	}
	payload, err := ix.encode(ix.Namespaces())
	if err != nil {
		t.Fatal(err)
	}
	for _, cut := range []int{len(payload) - 1, len(payload) / 2, 8} {
		path := filepath.Join(t.TempDir(), "cut.gidx")
		if err := fileformat.WriteFileAtomic(path, 0o644, func(w io.Writer) error {
			return fileformat.Encode(w, fileformat.KindIndex, indexVersion, payload[:cut])
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(path, LoadOptions{}); !errors.Is(err, ErrCorruptFile) {
			t.Errorf("cut at %d: err = %v", cut, err)
		}
	}
}

// sameLinks compares neighbour lists by value: nil and empty are equal.
func sameLinks(a, b [][][]int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return false
		}
		for l := range a[i] {
			if len(a[i][l]) != len(b[i][l]) {
				return false
			}
			for k := range a[i][l] {
				if a[i][l][k] != b[i][l][k] {
					return false
				}
			}
		}
	}
	return true
}
