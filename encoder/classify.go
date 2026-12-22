package encoder

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
)

// ErrNoClassifier means Classify was called on a model without a
// classification head.
var ErrNoClassifier = errors.New("encoder: model has no classification head")

// HasClassifier reports whether the model has a sequence classification
// head (pooler and classifier), as task checkpoints such as NLI models do.
// DeBERTa-v2 and XLM-R heads are loaded (ADR-019, ADR-021).
func (m *Model) HasClassifier() bool { return m.w.classifier != nil }

// Labels returns the names of the classifier outputs in order (id2label
// of config.json), for example entailment, neutral, contradiction. It is
// nil if the model has no classification head.
func (m *Model) Labels() []string {
	if !m.HasClassifier() {
		return nil
	}
	return append([]string(nil), m.labels...)
}

// Classify returns the logits of the classification head for every input:
// the first token's final state goes through the pooler (dense layer and
// activation) and the classifier (ContextPooler and classifier of
// DebertaV2ForSequenceClassification). For a pair such as premise and
// hypothesis, tokenize both with tokenize.Tokenizer.EncodePair and pass
// the IDs. Like Embed, inputs are not padded, so a pair gets the same
// logits alone and in any batch. Apply Softmax for probabilities.
func (m *Model) Classify(ctx context.Context, inputs []Input) ([][]float32, error) {
	if !m.HasClassifier() {
		return nil, ErrNoClassifier
	}
	ws := m.getWorkspace()
	defer m.putWorkspace(ws)
	st, err := m.forward(ctx, ws, inputs, false)
	if err != nil {
		return nil, err
	}
	H, nl := m.cfg.Hidden, m.cfg.NumLabels
	cls := make([]float32, len(inputs)*H)
	for i, off := range st.offsets[:len(inputs)] {
		copy(cls[i*H:(i+1)*H], st.hidden[off*H:(off+1)*H])
	}
	pooled := make([]float32, len(inputs)*H)
	workers := m.workerCount()
	m.w.pooler.apply(pooled, cls, len(inputs), workers)
	if m.cfg.Architecture == XLMRoberta {
		tanhInPlace(pooled) // RobertaClassificationHead always uses tanh (ADR-021)
	} else {
		activate(pooled, m.cfg.PoolerActivation)
	}
	block := make([]float32, len(inputs)*nl)
	m.w.classifier.apply(block, pooled, len(inputs), workers)
	out := make([][]float32, len(inputs))
	for i := range out {
		out[i] = block[i*nl : (i+1)*nl : (i+1)*nl]
	}
	return out, nil
}

// tanhInPlace applies tanh elementwise, computed in float64.
func tanhInPlace(x []float32) {
	for i, v := range x {
		x[i] = float32(math.Tanh(float64(v)))
	}
}

// Softmax returns the probabilities of logits, computed in float64.
func Softmax(logits []float32) []float32 {
	out := make([]float32, len(logits))
	if len(logits) == 0 {
		return out
	}
	maxL := logits[0]
	for _, v := range logits {
		maxL = max(maxL, v)
	}
	var sum float64
	e := make([]float64, len(logits))
	for i, v := range logits {
		e[i] = math.Exp(float64(v - maxL))
		sum += e[i]
	}
	for i := range out {
		out[i] = float32(e[i] / sum)
	}
	return out
}

// loadLabels reads id2label from config.json in dir and returns the labels
// ordered by id. Missing ids are named LABEL_<id>, as in transformers.
func loadLabels(dir string, n int) ([]string, error) {
	var v struct {
		ID2Label map[string]string `json:"id2label"`
	}
	if err := readJSON(filepath.Join(dir, "config.json"), &v); err != nil {
		return nil, err
	}
	labels := make([]string, n)
	for i := range labels {
		labels[i] = "LABEL_" + strconv.Itoa(i)
	}
	for k, name := range v.ID2Label {
		id, err := strconv.Atoi(k)
		if err != nil || id < 0 || id >= n {
			return nil, fmt.Errorf("%w: config.json id2label key %q", ErrCorruptFile, k)
		}
		labels[id] = name
	}
	return labels, nil
}
