package encoder

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/breskos/gopher-embed/internal/testcorpus"
	"github.com/breskos/gopher-embed/tokenize"
)

func tinyDir(name string) string { return filepath.Join(testcorpus.TinyModelDir(), name) }

func loadTiny(t testing.TB, name string, opts ...Option) (*Model, *tokenize.Tokenizer) {
	t.Helper()
	m, err := Load(tinyDir(name), opts...)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenize.Load(filepath.Join(tinyDir(name), "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	return m, tok
}

func inputs(t testing.TB, tok *tokenize.Tokenizer, texts ...string) []Input {
	t.Helper()
	out := make([]Input, len(texts))
	for i, s := range texts {
		e := tok.Encode(s)
		out[i] = Input{IDs: e.IDs, TypeIDs: e.TypeIDs}
	}
	return out
}

func sameBits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

var texts = []string{
	"Lea trinkt Kaffee im Café Krone.",
	"Wo trinkt Lea Kaffee?",
	"Donaudampfschifffahrtsgesellschaft",
	"Er sagte: „Komm her!“ Dann ging er.",
	"a",
}

// ENC-020, ENC-023: a text gets the same embedding alone and in a batch,
// bit for bit, and the batch keeps the input order.
func TestBatchEqualsSingle(t *testing.T) {
	for _, name := range []string{"wordpiece", "xlmr"} {
		m, tok := loadTiny(t, name)
		in := inputs(t, tok, texts...)
		batch, err := m.Embed(context.Background(), in)
		if err != nil {
			t.Fatal(err)
		}
		for i := range in {
			single, err := m.Embed(context.Background(), in[i:i+1])
			if err != nil {
				t.Fatal(err)
			}
			if !sameBits(single[0], batch[i]) {
				t.Errorf("%s: text %d differs between single and batch", name, i)
			}
		}
	}
}

// ENC-024, LP-4: the result does not depend on the number of workers.
func TestWorkersDeterministic(t *testing.T) {
	m1, tok := loadTiny(t, "wordpiece", WithWorkers(1))
	m8, _ := loadTiny(t, "wordpiece", WithWorkers(8))
	in := inputs(t, tok, texts...)
	a, err := m1.Embed(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	b, err := m8.Embed(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if !sameBits(a[i], b[i]) {
			t.Errorf("text %d differs between 1 and 8 workers", i)
		}
	}
}

// ENC-026
func TestCancel(t *testing.T) {
	m, tok := loadTiny(t, "wordpiece")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Embed(ctx, inputs(t, tok, texts...)); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
}

func TestInputErrors(t *testing.T) {
	m, _ := loadTiny(t, "wordpiece")
	long := make([]int, m.Config().MaxInputTokens()+1)
	cases := map[string][]Input{
		"empty":       {{IDs: nil}},
		"too long":    {{IDs: long}},
		"id range":    {{IDs: []int{2, 99999, 3}}},
		"negative id": {{IDs: []int{-1}}},
		"type range":  {{IDs: []int{2, 3}, TypeIDs: []int{0, 7}}},
		"type length": {{IDs: []int{2, 3}, TypeIDs: []int{0}}},
	}
	for name, in := range cases {
		if _, err := m.Embed(context.Background(), in); !errors.Is(err, ErrInput) {
			t.Errorf("%s: err = %v, want ErrInput", name, err)
		}
	}
	out, err := m.Embed(context.Background(), nil)
	if err != nil || len(out) != 0 {
		t.Errorf("no inputs: %v, %v", out, err)
	}
}

// ENC-021, ENC-022: pooling modes and normalization by option.
func TestPoolingModes(t *testing.T) {
	ctx := context.Background()
	base, tok := loadTiny(t, "wordpiece")
	in := inputs(t, tok, "Lea trinkt Kaffee.")
	states, err := base.HiddenStates(ctx, in[0])
	if err != nil {
		t.Fatal(err)
	}
	last := states[len(states)-1]
	H, L := base.Dim(), len(in[0].IDs)
	for _, p := range []Pooling{PoolMean, PoolCLS, PoolMax, PoolMeanSqrtLen} {
		m, _ := loadTiny(t, "wordpiece", WithPooling(p))
		got, err := m.Embed(ctx, in)
		if err != nil {
			t.Fatal(err)
		}
		for k := range H {
			var want float64
			switch p {
			case PoolCLS:
				want = float64(last[k])
			case PoolMax:
				want = math.Inf(-1)
				for tkn := range L {
					want = math.Max(want, float64(last[tkn*H+k]))
				}
			default:
				for tkn := range L {
					want += float64(last[tkn*H+k])
				}
				if p == PoolMean {
					want /= float64(L)
				} else {
					want /= math.Sqrt(float64(L))
				}
			}
			if math.Abs(float64(got[0][k])-want) > 1e-6 {
				t.Fatalf("%v: component %d = %v, want %v", p, k, got[0][k], want)
			}
		}
		if p.String() == "" {
			t.Error("empty pooling name")
		}
	}
	m, _ := loadTiny(t, "wordpiece", WithNormalize(true))
	got, _ := m.Embed(ctx, in)
	var n float64
	for _, v := range got[0] {
		n += float64(v) * float64(v)
	}
	if math.Abs(n-1) > 1e-6 {
		t.Errorf("normalized vector has squared norm %v", n)
	}
}

func TestConfigErrors(t *testing.T) {
	good := `{"model_type":"bert","vocab_size":10,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,` +
		`"intermediate_size":16,"hidden_act":"gelu","max_position_embeddings":16,"type_vocab_size":2}`
	if c, err := ParseConfig([]byte(good)); err != nil || c.LayerNormEps != 1e-12 || c.Architecture.String() != "bert" {
		t.Fatalf("good config: %+v, %v", c, err)
	}
	cases := map[string]struct {
		json string
		want error
	}{
		"broken":     {`{`, ErrCorruptFile},
		"model type": {strings.Replace(good, `"bert"`, `"deberta-v2"`, 1), ErrUnsupportedArchitecture},
		"activation": {strings.Replace(good, `"gelu"`, `"silu"`, 1), ErrUnsupportedArchitecture},
		"position":   {strings.Replace(good, `"type_vocab_size":2`, `"type_vocab_size":2,"position_embedding_type":"relative_key"`, 1), ErrUnsupportedArchitecture},
		"decoder":    {strings.Replace(good, `"type_vocab_size":2`, `"type_vocab_size":2,"is_decoder":true`, 1), ErrUnsupportedArchitecture},
		"heads":      {strings.Replace(good, `"num_attention_heads":2`, `"num_attention_heads":3`, 1), ErrCorruptFile},
		"zero":       {strings.Replace(good, `"hidden_size":8`, `"hidden_size":0`, 1), ErrCorruptFile},
		"huge":       {strings.Replace(good, `"num_hidden_layers":1`, `"num_hidden_layers":100000`, 1), ErrCorruptFile},
	}
	for name, c := range cases {
		if _, err := ParseConfig([]byte(c.json)); !errors.Is(err, c.want) {
			t.Errorf("%s: err = %v, want %v", name, err, c.want)
		}
	}
	for _, act := range []string{"gelu_new", "gelu_pytorch_tanh", "relu"} {
		if _, err := ParseConfig([]byte(strings.Replace(good, `"gelu"`, `"`+act+`"`, 1))); err != nil {
			t.Errorf("%s: %v", act, err)
		}
	}
	if Architecture(9).String() == "" {
		t.Error("empty architecture name")
	}
}

// copyTiny copies the tiny BERT model to a temporary directory so a test can
// damage it.
func copyTiny(t *testing.T) string {
	t.Helper()
	dst := t.TempDir()
	src := tinyDir("wordpiece")
	for _, f := range []string{"config.json", "model.safetensors", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json"} {
		data, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dst, f)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dst
}

// rewriteSafetensors changes the header of model.safetensors with edit and
// keeps the data.
func rewriteSafetensors(t *testing.T, dir string, edit func(h map[string]json.RawMessage), dataEdit func([]byte)) {
	t.Helper()
	p := filepath.Join(dir, "model.safetensors")
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	n := binary.LittleEndian.Uint64(b)
	var h map[string]json.RawMessage
	if err := json.Unmarshal(b[8:8+n], &h); err != nil {
		t.Fatal(err)
	}
	data := b[8+n:]
	if edit != nil {
		edit(h)
	}
	if dataEdit != nil {
		dataEdit(data)
	}
	nh, _ := json.Marshal(h)
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(nh)))
	out = append(append(out, nh...), data...)
	if err := os.WriteFile(p, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// ENC-011: missing, unexpected, misshaped and non-finite tensors are
// reported by name.
func TestWeightErrors(t *testing.T) {
	rename := func(from, to string) func(map[string]json.RawMessage) {
		return func(h map[string]json.RawMessage) { h[to] = h[from]; delete(h, from) }
	}
	cases := map[string]struct {
		edit    func(map[string]json.RawMessage)
		data    func([]byte)
		mention string
	}{
		"missing":    {func(h map[string]json.RawMessage) { delete(h, "encoder.layer.1.output.dense.bias") }, nil, "missing encoder.layer.1.output.dense.bias"},
		"unexpected": {rename("pooler.dense.bias", "encoder.layer.0.extra.bias"), nil, "unexpected encoder.layer.0.extra.bias"},
		"shape": {func(h map[string]json.RawMessage) {
			h["embeddings.LayerNorm.bias"] = h["embeddings.LayerNorm.bias"][:0]
			var v map[string]any
			json.Unmarshal(h["embeddings.LayerNorm.weight"], &v)
			v["shape"] = []int{2, 16}
			h["embeddings.LayerNorm.bias"], _ = json.Marshal(v)
			delete(h, "embeddings.LayerNorm.weight")
		}, nil, "wrong shape"},
		"nan": {nil, func(d []byte) {
			for i := 0; i+1 < len(d); i += 2 {
				d[i], d[i+1] = 0x00, 0x7E // f16 NaN everywhere
			}
		}, "NaN"},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			dir := copyTiny(t)
			rewriteSafetensors(t, dir, c.edit, c.data)
			_, err := Load(dir)
			if !errors.Is(err, ErrCorruptFile) {
				t.Fatalf("err = %v, want ErrCorruptFile", err)
			}
			if !strings.Contains(err.Error(), c.mention) {
				t.Errorf("error %q does not mention %q", err, c.mention)
			}
		})
	}
	// A prefixed checkpoint ("bert.") loads.
	dir := copyTiny(t)
	rewriteSafetensors(t, dir, func(h map[string]json.RawMessage) {
		var keys []string
		for k := range h {
			if k != "__metadata__" {
				keys = append(keys, k)
			}
		}
		for _, k := range keys {
			h["bert."+k] = h[k]
			delete(h, k)
		}
	}, nil)
	if _, err := Load(dir); err != nil {
		t.Errorf("prefixed checkpoint: %v", err)
	}
}

func TestLoadErrors(t *testing.T) {
	if _, err := Load(t.TempDir()); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("empty dir: %v", err)
	}
	write := func(dir, name, content string) {
		p := filepath.Join(dir, name)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	dir := copyTiny(t)
	write(dir, "model.safetensors", "garbage")
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("garbage weights: %v", err)
	}
	cases := map[string][2]string{
		"module":        {"modules.json", `[{"path":"x","type":"sentence_transformers.models.Dense"}]`},
		"two pooling":   {"1_Pooling/config.json", `{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":true}`},
		"weighted":      {"1_Pooling/config.json", `{"pooling_mode_weightedmean_tokens":true}`},
		"no prompt":     {"1_Pooling/config.json", `{"pooling_mode_mean_tokens":true,"include_prompt":false}`},
		"lowercase":     {"sentence_bert_config.json", `{"max_seq_length":64,"do_lower_case":true}`},
		"broken module": {"modules.json", `[`},
	}
	for name, c := range cases {
		dir := copyTiny(t)
		write(dir, c[0], c[1])
		_, err := Load(dir)
		if !errors.Is(err, ErrUnsupportedArchitecture) && !errors.Is(err, ErrCorruptFile) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// Without sentence-transformers files: mean pooling, no normalization,
	// the full position range.
	dir = copyTiny(t)
	for _, f := range []string{"modules.json", "sentence_bert_config.json"} {
		os.Remove(filepath.Join(dir, f))
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if m.Pooling() != PoolMean || m.Normalized() || m.MaxTokens() != m.Config().MaxPositions {
		t.Errorf("defaults: pooling %v, normalized %v, max %d", m.Pooling(), m.Normalized(), m.MaxTokens())
	}
}

func TestXLMRPositionIDs(t *testing.T) {
	m := &Model{cfg: Config{Architecture: XLMRoberta, PadTokenID: 1}}
	got := m.positionIDs(nil, []int{0, 5, 1, 7})
	want := []int{2, 3, 1, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("positions %v, want %v", got, want)
		}
	}
	c := Config{Architecture: XLMRoberta, MaxPositions: 514, PadTokenID: 1}
	if c.MaxInputTokens() != 512 {
		t.Errorf("MaxInputTokens = %d", c.MaxInputTokens())
	}
}

// Latency of one short sentence and throughput of a batch for the candidate
// models (NFA-010, NFA-011), if present.
func BenchmarkEmbed(b *testing.B) {
	type entry struct {
		m   *Model
		tok *tokenize.Tokenizer
	}
	models := map[string]entry{}
	m, tok := loadTiny(b, "wordpiece")
	models["tiny"] = entry{m, tok}
	for _, cm := range testcorpus.CandidateModels {
		if p := cm.File("model.safetensors"); p != "" {
			dir := filepath.Dir(p)
			for _, w := range []int{1, 0} {
				m, err := Load(dir, WithWorkers(w))
				if err != nil {
					b.Fatal(err)
				}
				tok, err := tokenize.Load(filepath.Join(dir, "tokenizer.json"))
				if err != nil {
					b.Fatal(err)
				}
				name := cm.Slug + "/1core"
				if w == 0 {
					name = cm.Slug + "/allcores"
				}
				models[name] = entry{m, tok}
			}
			break // one candidate is enough for timing
		}
	}
	short := "Lea trinkt Kaffee im Café Krone."
	batch := make([]string, 32)
	for i := range batch {
		batch[i] = texts[i%len(texts)] + " " + short
	}
	for name, e := range models {
		one := inputs(b, e.tok, short)
		many := inputs(b, e.tok, batch...)
		b.Run(name+"/sentence", func(b *testing.B) {
			for b.Loop() {
				if _, err := e.m.Embed(context.Background(), one); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(len(one[0].IDs)), "tokens")
		})
		b.Run(name+"/batch32", func(b *testing.B) {
			for b.Loop() {
				if _, err := e.m.Embed(context.Background(), many); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(32*b.N)/b.Elapsed().Seconds(), "sentences/s")
		})
	}
}

// bytesPerCall returns the average heap bytes allocated by f.
func bytesPerCall(f func()) float64 {
	f() // warm up pools
	var a, b runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&a)
	const n = 20
	for range n {
		f()
	}
	runtime.ReadMemStats(&b)
	return float64(b.TotalAlloc-a.TotalAlloc) / n
}

// NFA-013: a reused model allocates only its result and a constant amount;
// the working memory does not grow with the number of tokens.
func TestEmbedSteadyStateAllocations(t *testing.T) {
	m, tok := loadTiny(t, "wordpiece", WithWorkers(1))
	short := inputs(t, tok, "Lea trinkt Kaffee.")
	long := inputs(t, tok, strings.Repeat("Lea trinkt Kaffee im Café Krone und erzählt Jonas von ihrem Tag. ", 6))
	run := func(in []Input) func() {
		return func() {
			if _, err := m.Embed(context.Background(), in); err != nil {
				t.Fatal(err)
			}
		}
	}
	bs, bl := bytesPerCall(run(short)), bytesPerCall(run(long))
	t.Logf("bytes per call: short %.0f, long %.0f (%d tokens)", bs, bl, len(long[0].IDs))
	// Without reuse, the long text needs > 100 KB of buffers per call.
	if bl > 4096 || bl > bs+1024 {
		t.Errorf("steady state allocates %.0f bytes for %d tokens (short: %.0f)", bl, len(long[0].IDs), bs)
	}
}
