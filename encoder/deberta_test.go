package encoder

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

type debertaCase struct {
	InputIDs     []int         `json:"input_ids"`
	HiddenStates [][][]float64 `json:"hidden_states"`
	Logits       []float64     `json:"logits"`
}

func readDebertaReference(t *testing.T) map[string]debertaCase {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(tinyDir("deberta"), "reference", "deberta.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Cases map[string]debertaCase `json:"cases"`
	}
	if err := json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	return ref.Cases
}

// ENC-004, ENC-050, ENC-052: the tiny DeBERTa-v2 classifier, layer by layer
// and logits, against transformers. Inputs of up to 64 tokens with 8
// position buckets exercise the logarithmic buckets.
func TestReferenceTinyDeberta(t *testing.T) {
	m, tok := loadTiny(t, "deberta")
	c := m.Config()
	if c.Architecture != DebertaV2 || c.PositionBuckets != 8 || c.MaxRelative != 64 || c.NumLabels != 3 ||
		c.TypeVocabSize != 0 || m.MaxTokens() != 64 || !m.HasClassifier() {
		t.Fatalf("config %+v, max tokens %d", c, m.MaxTokens())
	}
	if got := m.Labels(); !reflect.DeepEqual(got, []string{"entailment", "neutral", "contradiction"}) {
		t.Errorf("labels %v", got)
	}
	cases := readDebertaReference(t)
	var inputs []Input
	var want [][]float64
	for id, rc := range cases {
		states, err := m.HiddenStates(context.Background(), Input{IDs: rc.InputIDs})
		if err != nil {
			t.Fatal(err)
		}
		if len(states) != len(rc.HiddenStates) {
			t.Fatalf("%s: %d states, want %d", id, len(states), len(rc.HiddenStates))
		}
		H := m.Dim()
		for l, ws := range rc.HiddenStates {
			worst := 0.0
			for tkn, row := range ws {
				for k, w := range row {
					worst = math.Max(worst, math.Abs(float64(states[l][tkn*H+k])-w))
				}
			}
			if worst > maxAbsErr {
				t.Errorf("%s layer %d: max |Δ| %.2g", id, l, worst)
			}
		}
		inputs = append(inputs, Input{IDs: rc.InputIDs})
		want = append(want, rc.Logits)
	}
	got, err := m.Classify(context.Background(), inputs)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for i := range want {
		for k, w := range want[i] {
			worst = math.Max(worst, math.Abs(float64(got[i][k])-w))
		}
	}
	if worst > maxAbsErr {
		t.Errorf("logits: max |Δ| %.2g", worst)
	}
	t.Logf("logits: max |Δ| %.2g over %d inputs", worst, len(want))

	// The tokenizer produces the Python IDs, type IDs of pairs are ignored.
	e, err := tok.EncodePair("Wie spät ist es?", "Es ist drei Uhr.")
	if err != nil {
		t.Fatal(err)
	}
	a, err := m.Classify(context.Background(), []Input{{IDs: e.IDs, TypeIDs: e.TypeIDs}})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := m.Classify(context.Background(), []Input{{IDs: e.IDs}})
	if !reflect.DeepEqual(a, b) {
		t.Errorf("type IDs changed the logits: %v vs %v", a, b)
	}
	if _, err := m.Embed(context.Background(), []Input{{IDs: e.IDs}}); err != nil {
		t.Error(err)
	}
}

// ENC-020, ENC-024 for DeBERTa: batch composition and worker count do not
// change the result.
func TestDebertaBatchAndWorkers(t *testing.T) {
	cases := readDebertaReference(t)
	var inputs []Input
	for _, id := range []string{"alltag-01", "pair-3", "alltag-03", "pair-0"} {
		inputs = append(inputs, Input{IDs: cases[id].InputIDs})
	}
	m1, _ := loadTiny(t, "deberta", WithWorkers(1))
	m8, _ := loadTiny(t, "deberta", WithWorkers(8))
	batch, err := m8.Classify(context.Background(), inputs)
	if err != nil {
		t.Fatal(err)
	}
	for i, in := range inputs {
		single, err := m1.Classify(context.Background(), []Input{in})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(single[0], batch[i]) {
			t.Errorf("input %d: alone %v, in batch %v", i, single[0], batch[i])
		}
	}
	if _, err := m1.Classify(context.Background(), []Input{{IDs: []int{0, 9999}}}); !errors.Is(err, ErrInput) {
		t.Errorf("out of vocabulary: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m1.Classify(ctx, inputs); !errors.Is(err, context.Canceled) {
		t.Errorf("cancel: %v", err)
	}
}

// ENC-012, ENC-040: a DeBERTa model survives Save and Load, float32 and
// int8, with its head and labels.
func TestDebertaQuantizeSaveLoad(t *testing.T) {
	m, _ := loadTiny(t, "deberta")
	cases := readDebertaReference(t)
	var inputs []Input
	for _, rc := range cases {
		inputs = append(inputs, Input{IDs: rc.InputIDs})
	}
	for _, model := range []*Model{m, m.Quantize()} {
		want, err := model.Classify(context.Background(), inputs)
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		for _, f := range []string{"config.json", "tokenizer.json"} {
			data, _ := os.ReadFile(filepath.Join(tinyDir("deberta"), f))
			os.WriteFile(filepath.Join(dir, f), data, 0o644)
		}
		if err := model.Save(filepath.Join(dir, GembFile)); err != nil {
			t.Fatal(err)
		}
		for _, opts := range [][]Option{nil, {WithoutMemoryMap()}} {
			loaded, err := Load(dir, opts...)
			if err != nil {
				t.Fatal(err)
			}
			got, err := loaded.Classify(context.Background(), inputs)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, want) || loaded.Quantization() != model.Quantization() ||
				!reflect.DeepEqual(loaded.Labels(), m.Labels()) {
				t.Errorf("%s: after Save/Load %v, before %v", model.Quantization(), got[0], want[0])
			}
		}
	}
	// int8 stays close to float32.
	f, _ := m.Classify(context.Background(), inputs)
	q, _ := m.Quantize().Classify(context.Background(), inputs)
	for i := range f {
		for k := range f[i] {
			if d := math.Abs(float64(f[i][k] - q[i][k])); d > 0.2 {
				t.Errorf("int8 logit %d/%d: %v vs %v", i, k, q[i][k], f[i][k])
			}
		}
	}
}

// The bucket function agrees with transformers for every distance of the
// real configuration (256 buckets, 512 positions).
func TestRelativeBucketsReference(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "testdata", "reference", "nli", "mdeberta-v3-base-xnli", "buckets.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Buckets  int   `json:"position_buckets"`
		MaxPos   int   `json:"max_position"`
		Positive []int `json:"positive"`
		Negative []int `json:"negative"`
	}
	if err := json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	table := relativeBuckets(ref.Buckets, ref.MaxPos, len(ref.Positive))
	span := ref.Buckets
	for d := range ref.Positive {
		if int(table[d]) != ref.Positive[d] {
			t.Errorf("bucket(%d) = %d, want %d", d, table[d], ref.Positive[d])
		}
		// relIndex(i, j) uses i - j; the reference row for query 0 and key d
		// is bucket(-d).
		if got, want := relIndex(table, span, 0, d), min(max(ref.Negative[d]+span, 0), 2*span-1); got != want {
			t.Errorf("relIndex(0, %d) = %d, want %d", d, got, want)
		}
	}
}

// ENC-003: DeBERTa options outside the supported variant are rejected by
// name.
func TestDebertaConfigErrors(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(tinyDir("deberta"), "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	good := string(data)
	if _, err := ParseConfig(data); err != nil {
		t.Fatal(err)
	}
	set := func(field, value string) string {
		var v map[string]any
		json.Unmarshal(data, &v)
		if value == "" {
			delete(v, field)
		} else {
			var x any
			json.Unmarshal([]byte(value), &x)
			v[field] = x
		}
		out, _ := json.Marshal(v)
		return string(out)
	}
	cases := map[string]struct {
		json string
		want error
		in   string
	}{
		"relative":     {set("relative_attention", "false"), ErrUnsupportedArchitecture, "relative_attention"},
		"buckets":      {set("position_buckets", "-1"), ErrUnsupportedArchitecture, "position_buckets"},
		"c2p only":     {set("pos_att_type", `["c2p"]`), ErrUnsupportedArchitecture, "pos_att_type"},
		"no att":       {set("pos_att_type", ""), ErrUnsupportedArchitecture, "pos_att_type"},
		"bad att":      {set("pos_att_type", `7`), ErrCorruptFile, "pos_att_type"},
		"share":        {set("share_att_key", "false"), ErrUnsupportedArchitecture, "share_att_key"},
		"norm":         {set("norm_rel_ebd", `"none"`), ErrUnsupportedArchitecture, "norm_rel_ebd"},
		"absolute":     {set("position_biased_input", "true"), ErrUnsupportedArchitecture, "position_biased_input"},
		"absolute def": {set("position_biased_input", ""), ErrUnsupportedArchitecture, "position_biased_input"},
		"emb size":     {set("embedding_size", "16"), ErrUnsupportedArchitecture, "embedding_size"},
		"conv":         {set("conv_kernel_size", "3"), ErrUnsupportedArchitecture, "conv_kernel_size"},
		"head size":    {set("attention_head_size", "4"), ErrUnsupportedArchitecture, "attention_head_size"},
		"pooler size":  {set("pooler_hidden_size", "16"), ErrUnsupportedArchitecture, "pooler_hidden_size"},
		"pooler act":   {set("pooler_hidden_act", `"silu"`), ErrUnsupportedArchitecture, "pooler_hidden_act"},
		"types":        {set("type_vocab_size", "2"), ErrUnsupportedArchitecture, "token type"},
		"huge":         {set("position_buckets", "1000000"), ErrCorruptFile, "implausibly"},
	}
	for name, c := range cases {
		_, err := ParseConfig([]byte(c.json))
		if !errors.Is(err, c.want) || !strings.Contains(err.Error(), c.in) {
			t.Errorf("%s: err = %v, want %v mentioning %q", name, err, c.want, c.in)
		}
	}
	// Older configs write pos_att_type as a string; the pooler activation
	// defaults to gelu; max_relative_positions overrides the position limit.
	c, err := ParseConfig([]byte(set("pos_att_type", `"P2C | c2p"`)))
	if err != nil {
		t.Error(err)
	}
	if c, err = ParseConfig([]byte(set("pooler_hidden_act", ""))); err != nil || c.PoolerActivation != GELU {
		t.Errorf("default pooler activation: %v, %v", c.PoolerActivation, err)
	}
	if c, err = ParseConfig([]byte(set("max_relative_positions", "128"))); err != nil || c.MaxRelative != 128 {
		t.Errorf("max_relative_positions: %d, %v", c.MaxRelative, err)
	}
	if c.Architecture.String() != "deberta-v2" || good == "" {
		t.Error(c.Architecture)
	}
}

// Classify needs a head; labels must be well-formed; Softmax sums to one.
func TestClassifyErrors(t *testing.T) {
	m, _ := loadTiny(t, "wordpiece")
	if m.HasClassifier() || m.Labels() != nil {
		t.Error("BERT test model has no head")
	}
	if _, err := m.Classify(context.Background(), []Input{{IDs: []int{1}}}); !errors.Is(err, ErrNoClassifier) {
		t.Errorf("err = %v", err)
	}
	dir := t.TempDir()
	cfg := filepath.Join(dir, "config.json")
	os.WriteFile(cfg, []byte(`{"id2label":{"0":"a","2":"c"}}`), 0o644)
	if l, err := loadLabels(dir, 3); err != nil || !reflect.DeepEqual(l, []string{"a", "LABEL_1", "c"}) {
		t.Errorf("labels %v, %v", l, err)
	}
	os.WriteFile(cfg, []byte(`{"id2label":{"x":"a"}}`), 0o644)
	if _, err := loadLabels(dir, 3); !errors.Is(err, ErrCorruptFile) {
		t.Errorf("bad key: %v", err)
	}
	os.Remove(cfg)
	if _, err := loadLabels(dir, 3); err == nil {
		t.Error("missing config")
	}
	p := Softmax([]float32{1, 2, 3})
	if s := p[0] + p[1] + p[2]; math.Abs(float64(s)-1) > 1e-6 || p[2] < p[1] {
		t.Errorf("softmax %v", p)
	}
	if len(Softmax(nil)) != 0 {
		t.Error("softmax of nothing")
	}
}

// A DeBERTa checkpoint with a head of the wrong shape or a missing tensor
// is rejected with the tensor name.
func TestDebertaWeightErrors(t *testing.T) {
	m, _ := loadTiny(t, "deberta")
	if m.w.pooler == nil || len(m.w.layers[0].posQ) != 16*32 {
		t.Fatal("head or position projections missing")
	}
	dir := t.TempDir()
	for _, f := range []string{"config.json", "model.safetensors"} {
		data, _ := os.ReadFile(filepath.Join(tinyDir("deberta"), f))
		os.WriteFile(filepath.Join(dir, f), data, 0o644)
	}
	// Claim four labels: the classifier has three rows.
	data, _ := os.ReadFile(filepath.Join(dir, "config.json"))
	bad := strings.Replace(string(data), `"2": "contradiction"`, `"2": "contradiction", "3": "other"`, 1)
	os.WriteFile(filepath.Join(dir, "config.json"), []byte(bad), 0o644)
	if _, err := Load(dir); !errors.Is(err, ErrCorruptFile) || !strings.Contains(err.Error(), "classifier.weight") {
		t.Errorf("err = %v", err)
	}
}
