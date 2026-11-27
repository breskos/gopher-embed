package fileformat

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func encode(t testing.TB, kind Kind, version uint32, payload []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := Encode(&buf, kind, version, payload); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestRoundTrip(t *testing.T) {
	for _, payload := range [][]byte{nil, {1}, bytes.Repeat([]byte("abc"), 1<<20)} {
		data := encode(t, KindIndex, 3, payload)
		if len(data) != HeaderSize+len(payload)+TrailerSize {
			t.Fatalf("size = %d", len(data))
		}
		hdr, got, err := Decode(bytes.NewReader(data), KindIndex, 1<<30)
		if err != nil {
			t.Fatal(err)
		}
		if hdr.Version != 3 || hdr.Kind != KindIndex || hdr.PayloadLen != uint64(len(payload)) {
			t.Errorf("header = %+v", hdr)
		}
		if !bytes.Equal(got, payload) {
			t.Errorf("payload mismatch (len %d vs %d)", len(got), len(payload))
		}
	}
}

// IDX-042: same content, same bytes.
func TestDeterministic(t *testing.T) {
	a := encode(t, KindModel, 1, []byte("hello"))
	b := encode(t, KindModel, 1, []byte("hello"))
	if !bytes.Equal(a, b) {
		t.Error("encoding is not deterministic")
	}
}

// IDX-044, NFA-020: every damaged file gives an error, never a panic.
func TestDecodeErrors(t *testing.T) {
	good := encode(t, KindIndex, 1, []byte("payload"))
	flip := func(i int) []byte {
		d := bytes.Clone(good)
		d[i] ^= 0xff
		return d
	}
	cases := []struct {
		name string
		data []byte
		kind Kind
		max  uint64
		want error
	}{
		{"empty", nil, KindIndex, 100, ErrCorrupt},
		{"short header", good[:10], KindIndex, 100, ErrCorrupt},
		{"bad magic", flip(0), KindIndex, 100, ErrCorrupt},
		{"wrong kind", good, KindModel, 100, ErrWrongKind},
		{"flags set", flip(12), KindIndex, 100, ErrCorrupt},
		{"too large", good, KindIndex, 3, ErrTooLarge},
		{"huge length", flip(23), KindIndex, 1 << 62, ErrTooLarge},
		{"length beyond data", flip(18), KindIndex, 1 << 62, ErrCorrupt},
		{"truncated payload", good[:HeaderSize+3], KindIndex, 100, ErrCorrupt},
		{"missing checksum", good[:len(good)-2], KindIndex, 100, ErrCorrupt},
		{"payload bit flip", flip(HeaderSize + 1), KindIndex, 100, ErrCorrupt},
		{"version bit flip", flip(8), KindIndex, 100, ErrCorrupt},
		{"checksum bit flip", flip(len(good) - 1), KindIndex, 100, ErrCorrupt},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := Decode(bytes.NewReader(c.data), c.kind, c.max)
			if !errors.Is(err, c.want) {
				t.Errorf("err = %v, want %v", err, c.want)
			}
		})
	}
}

func TestWriterSizeChecks(t *testing.T) {
	var buf bytes.Buffer
	fw, err := NewWriter(&buf, KindModel, 1, 4)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fw.Write([]byte("12345")); !errors.Is(err, ErrSizeMismatch) {
		t.Errorf("overlong write: err = %v", err)
	}
	fw.Write([]byte("12"))
	if err := fw.Close(); !errors.Is(err, ErrSizeMismatch) {
		t.Errorf("short close: err = %v", err)
	}
	if err := fw.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
	if _, err := fw.Write([]byte("x")); err == nil {
		t.Error("write after Close succeeded")
	}
}

func TestStreamingWriter(t *testing.T) {
	var buf bytes.Buffer
	fw, err := NewWriter(&buf, KindModel, 2, 6)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"ab", "cd", "ef"} {
		if _, err := io.WriteString(fw, p); err != nil {
			t.Fatal(err)
		}
	}
	if err := fw.Close(); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(buf.Bytes(), encode(t, KindModel, 2, []byte("abcdef"))) {
		t.Error("streaming and Encode differ")
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

func TestWriterPropagatesErrors(t *testing.T) {
	if _, err := NewWriter(failWriter{}, KindModel, 1, 0); err == nil {
		t.Error("NewWriter: no error")
	}
	if err := Encode(failWriter{}, KindModel, 1, nil); err == nil {
		t.Error("Encode: no error")
	}
}

func TestKindString(t *testing.T) {
	if got := KindIndex.String(); got != `"INDX"` {
		t.Errorf("String = %s", got)
	}
}

// IDX-041
func TestWriteFileAtomic(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "world.idx")
	write := func(content string) error {
		return WriteFileAtomic(path, 0o644, func(w io.Writer) error {
			_, err := io.WriteString(w, content)
			return err
		})
	}
	if err := write("v1"); err != nil {
		t.Fatal(err)
	}
	if err := write("v2"); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(path); string(got) != "v2" {
		t.Errorf("content = %q, want v2", got)
	}

	// A failing write leaves the previous version and no temporary files.
	err := WriteFileAtomic(path, 0o644, func(w io.Writer) error {
		io.WriteString(w, "partial")
		return errors.New("crash")
	})
	if err == nil {
		t.Fatal("no error")
	}
	if got, _ := os.ReadFile(path); string(got) != "v2" {
		t.Errorf("after failed write: content = %q, want v2", got)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		var names []string
		for _, e := range entries {
			names = append(names, e.Name())
		}
		t.Errorf("leftover files: %s", strings.Join(names, ", "))
	}

	if err := WriteFileAtomic(filepath.Join(dir, "missing", "x"), 0o644, func(io.Writer) error { return nil }); err == nil {
		t.Error("write into missing directory succeeded")
	}
}

// NFA-021
func FuzzDecode(f *testing.F) {
	f.Add(encode(f, KindIndex, 1, []byte("payload")))
	f.Add(encode(f, KindIndex, 1, nil))
	f.Add([]byte("GEMBINDX"))
	f.Fuzz(func(t *testing.T, data []byte) {
		hdr, payload, err := Decode(bytes.NewReader(data), KindIndex, 1<<20)
		if err != nil {
			return
		}
		// Whatever decodes must re-encode to the same bytes.
		again := encode(t, KindIndex, hdr.Version, payload)
		if !bytes.Equal(again, data[:len(again)]) {
			t.Fatal("decode/encode not stable")
		}
	})
}

func TestDecodeFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "f")
	payload := bytes.Repeat([]byte("xyz"), 1000)
	os.WriteFile(path, encode(t, KindModel, 4, payload), 0o644)
	hdr, got, err := DecodeFile(path, KindModel)
	if err != nil || hdr.Version != 4 || !bytes.Equal(got, payload) {
		t.Fatalf("DecodeFile: %v, %+v", err, hdr)
	}
	if _, _, err := DecodeFile(path, KindIndex); !errors.Is(err, ErrWrongKind) {
		t.Errorf("kind: %v", err)
	}
	good, _ := os.ReadFile(path)
	cases := map[string][]byte{
		"empty":     {},
		"short":     good[:10],
		"truncated": good[:len(good)-1],
		"length":    append(bytes.Clone(good), 0),
	}
	for _, i := range []int{0, 12, HeaderSize + 5, len(good) - 1} {
		b := bytes.Clone(good)
		b[i] ^= 1
		cases[fmt.Sprint("flip", i)] = b
	}
	for name, b := range cases {
		os.WriteFile(path, b, 0o644)
		if _, _, err := DecodeFile(path, KindModel); !errors.Is(err, ErrCorrupt) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, _, err := DecodeFile(filepath.Join(dir, "missing"), KindModel); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing: %v", err)
	}
}

// ENC-013: MapFile gives the same payload as DecodeFile and the same errors.
func TestMapFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "f")
	payload := []byte("hello mapped world")
	if err := WriteFileAtomic(path, 0o644, func(w io.Writer) error { return Encode(w, KindModel, 3, payload) }); err != nil {
		t.Fatal(err)
	}
	hdr, got, unmap, err := MapFile(path, KindModel)
	if err != nil {
		t.Fatal(err)
	}
	if hdr.Version != 3 || string(got) != string(payload) {
		t.Errorf("MapFile = %v %q", hdr, got)
	}
	if unmap != nil {
		if err := unmap(); err != nil {
			t.Error(err)
		}
	}
	if _, _, _, err := MapFile(path, KindIndex); !errors.Is(err, ErrWrongKind) {
		t.Errorf("wrong kind: %v", err)
	}
	empty := filepath.Join(dir, "empty")
	os.WriteFile(empty, nil, 0o644)
	if _, _, _, err := MapFile(empty, KindModel); !errors.Is(err, ErrCorrupt) {
		t.Errorf("empty file: %v", err)
	}
	if _, _, _, err := MapFile(filepath.Join(dir, "missing"), KindModel); err == nil {
		t.Error("missing file: no error")
	}
}
