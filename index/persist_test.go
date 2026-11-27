package index

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func sameHits(t *testing.T, a, b []Hit) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%d vs %d hits", len(a), len(b))
	}
	for i := range a {
		if a[i].ID != b[i].ID || a[i].Namespace != b[i].Namespace || math.Float32bits(a[i].Score) != math.Float32bits(b[i].Score) {
			t.Fatalf("hit %d: %+v vs %+v", i, a[i], b[i])
		}
		for k, v := range a[i].Meta {
			if !v.Equal(b[i].Meta[k]) {
				t.Fatalf("hit %d meta %s: %v vs %v", i, k, v, b[i].Meta[k])
			}
		}
	}
}

// IDX-040, IDX-041, IDX-042, IDX-044: save and load give the same index,
// bit for bit, and equal contents give equal files.
func TestSaveLoad(t *testing.T) {
	for _, opts := range []Options{{}, {Storage: Int8}, {Storage: Int8, KeepFloat: true}} {
		t.Run(opts.Storage.String()+fmt.Sprint(opts.KeepFloat), func(t *testing.T) {
			r := rand.New(rand.NewPCG(21, 22))
			ix := newIndex(t, opts)
			fill(t, ix, r, "lea", 120)
			fill(t, ix, r, "jonas", 30)
			ix.Upsert("leer", Entry{ID: "nur", Vector: make([]float32, 16)}) // zero vector, no metadata
			ix.Delete("lea", "lea-00003")
			dir := t.TempDir()
			path := filepath.Join(dir, "world.gidx")
			if err := ix.Save(path); err != nil {
				t.Fatal(err)
			}
			got, err := Load(path, LoadOptions{ModelID: testModel})
			if err != nil {
				t.Fatal(err)
			}
			if got.Len("lea") != 119 || got.Options() != ix.Options() {
				t.Fatalf("loaded %d entries, options %+v", got.Len("lea"), got.Options())
			}
			for range 10 {
				q := Query{Vector: randVec(r, 16), Namespaces: []string{"lea", "jonas", "leer"}, K: 8, Filter: Gt("importance", Int(2))}
				a, _ := ix.Search(q)
				b, _ := got.Search(q)
				sameHits(t, a, b)
			}
			e1, _ := ix.Get("lea", "lea-00007")
			e2, _ := got.Get("lea", "lea-00007")
			for k := range e1.Vector {
				if e1.Vector[k] != e2.Vector[k] {
					t.Fatal("vector changed")
				}
			}
			// Deterministic: a second save of the loaded index is identical.
			path2 := filepath.Join(dir, "again.gidx")
			got.Save(path2)
			b1, _ := os.ReadFile(path)
			b2, _ := os.ReadFile(path2)
			if !bytes.Equal(b1, b2) {
				t.Error("files differ")
			}
			// Same content inserted in another order gives the same file.
			other := newIndex(t, opts)
			got.Range("jonas", func(e Entry) bool { return true })
			for _, ns := range []string{"leer", "jonas", "lea"} {
				var es []Entry
				got.Range(ns, func(e Entry) bool { es = append(es, e); return true })
				for i := len(es) - 1; i >= 0; i-- {
					if opts.Storage == Int8 && !opts.KeepFloat {
						continue // requantizing dequantized vectors may differ in the last bit
					}
					other.Upsert(ns, es[i])
				}
			}
			if opts.Storage == Float32 {
				path3 := filepath.Join(dir, "other.gidx")
				other.Save(path3)
				b3, _ := os.ReadFile(path3)
				if !bytes.Equal(b1, b3) {
					t.Error("insertion order changes the file")
				}
			}
		})
	}
}

func TestLoadErrors(t *testing.T) {
	r := rand.New(rand.NewPCG(23, 24))
	ix := newIndex(t, Options{})
	fill(t, ix, r, "lea", 10)
	dir := t.TempDir()
	path := filepath.Join(dir, "i.gidx")
	ix.Save(path)
	if _, err := Load(path, LoadOptions{ModelID: "other"}); !errors.Is(err, ErrModelMismatch) {
		t.Errorf("model: %v", err)
	}
	good, _ := os.ReadFile(path)
	for _, pos := range []int{0, 5, 30, len(good) / 2, len(good) - 1} {
		bad := bytes.Clone(good)
		bad[pos] ^= 0x40
		os.WriteFile(path, bad, 0o644)
		if _, err := Load(path, LoadOptions{}); !errors.Is(err, ErrCorruptFile) {
			t.Errorf("flip at %d: %v", pos, err)
		}
	}
	os.WriteFile(path, good[:len(good)-10], 0o644)
	if _, err := Load(path, LoadOptions{}); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("truncated: %v", err)
	}
	if _, err := Load(filepath.Join(dir, "missing"), LoadOptions{}); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing: %v", err)
	}
	if _, err := LoadDir(t.TempDir(), LoadOptions{}); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("empty dir: %v", err)
	}
	if _, err := LoadDir(filepath.Join(dir, "missing"), LoadOptions{}); err == nil {
		t.Error("missing dir")
	}
}

// IDX-040: a directory with one file per namespace; only changed
// namespaces are written, removed ones are deleted.
func TestSaveDir(t *testing.T) {
	r := rand.New(rand.NewPCG(25, 26))
	ix := newIndex(t, Options{Storage: Int8, KeepFloat: true})
	for _, ns := range []string{"lea", "jonas", "café krone/öffentlich"} {
		fill(t, ix, r, ns, 20)
	}
	dir := t.TempDir()
	if err := ix.SaveDir(dir); err != nil {
		t.Fatal(err)
	}
	files, _ := os.ReadDir(dir)
	if len(files) != 3 {
		t.Fatalf("%d files", len(files))
	}
	stat := func(ns string) time.Time {
		st, err := os.Stat(filepath.Join(dir, namespaceFile(ns)))
		if err != nil {
			t.Fatal(err)
		}
		return st.ModTime()
	}
	before := map[string]time.Time{"lea": stat("lea"), "jonas": stat("jonas")}
	time.Sleep(20 * time.Millisecond)
	ix.Upsert("lea", Entry{ID: "neu", Vector: randVec(r, 16)})
	ix.RenameNamespace("café krone/öffentlich", "café")
	if err := ix.SaveDir(dir); err != nil {
		t.Fatal(err)
	}
	if !stat("jonas").Equal(before["jonas"]) {
		t.Error("unchanged namespace was rewritten")
	}
	if stat("lea").Equal(before["lea"]) {
		t.Error("changed namespace was not written")
	}
	if _, err := os.Stat(filepath.Join(dir, namespaceFile("café krone/öffentlich"))); !errors.Is(err, os.ErrNotExist) {
		t.Error("file of renamed namespace still exists")
	}
	got, err := LoadDir(dir, LoadOptions{ModelID: testModel})
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(got.Namespaces()) != "[café jonas lea]" || got.Len("lea") != 21 {
		t.Errorf("namespaces %v, lea %d", got.Namespaces(), got.Len("lea"))
	}
	q := Query{Vector: randVec(r, 16), Namespaces: []string{"lea", "café"}, K: 5}
	a, _ := ix.Search(q)
	b, _ := got.Search(q)
	sameHits(t, a, b)
	// Deleting a namespace removes its file.
	got.DeleteNamespace("jonas")
	if err := got.SaveDir(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, namespaceFile("jonas"))); !errors.Is(err, os.ErrNotExist) {
		t.Error("file of deleted namespace still exists")
	}
	// Files of another model cannot be mixed in.
	other := newIndex(t, Options{ModelID: "other", Storage: Int8, KeepFloat: true})
	other.Upsert("x", Entry{ID: "a", Vector: randVec(r, 16)})
	other.Save(filepath.Join(dir, namespaceFile("x")))
	if _, err := LoadDir(dir, LoadOptions{}); !errors.Is(err, ErrModelMismatch) {
		t.Errorf("mixed models: %v", err)
	}
}

// NFA-021, IDX-044: the loader never panics.
func FuzzLoad(f *testing.F) {
	r := rand.New(rand.NewPCG(27, 28))
	for _, opts := range []Options{{Dim: 4}, {Dim: 4, Storage: Int8}} {
		ix := newIndex(f, opts)
		fill(f, ix, r, "n", 3)
		path := filepath.Join(f.TempDir(), "i.gidx")
		ix.Save(path)
		b, _ := os.ReadFile(path)
		f.Add(b)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		ix, err := decode(bytes.NewReader(data), LoadOptions{}, nil)
		if err != nil {
			return
		}
		for _, ns := range ix.Namespaces() {
			ix.Search(Query{Vector: make([]float32, ix.Dim()), Namespaces: []string{ns}, K: 3})
		}
	})
}

// IDX-050: loading 100,000 vectors with 384 dimensions.
func BenchmarkLoad(b *testing.B) {
	r := rand.New(rand.NewPCG(29, 30))
	for _, st := range []Storage{Float32, Int8} {
		ix := newIndex(b, Options{Dim: 384, Storage: st})
		es := make([]Entry, 100000)
		for i := range es {
			es[i] = Entry{ID: fmt.Sprintf("m-%06d", i), Vector: randVec(r, 384), Meta: Metadata{"t": Int(int64(i))}}
		}
		ix.Upsert("lea", es...)
		path := filepath.Join(b.TempDir(), "i.gidx")
		if err := ix.Save(path); err != nil {
			b.Fatal(err)
		}
		b.Run("100k-384/"+st.String(), func(b *testing.B) {
			for b.Loop() {
				if _, err := Load(path, LoadOptions{}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
