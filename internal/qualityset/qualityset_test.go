package qualityset

import "testing"

func TestTexts(t *testing.T) {
	ts := Texts()
	if len(ts) < 80 {
		t.Fatalf("%d texts", len(ts))
	}
	for i, s := range ts {
		if s == "" {
			t.Errorf("text %d empty", i)
		}
	}
}

func TestCompare(t *testing.T) {
	a := [][]float32{{1, 0}, {0, 1}, {1, 1}, {1, -1}}
	r := Compare(a, a)
	if r.MeanCosine < 0.999999 || r.MinCosine < 0.999999 || r.RecallLoss != 0 || !r.OK() {
		t.Errorf("identical: %+v", r)
	}
	b := [][]float32{{0, 1}, {1, 0}, {1, 1}, {-1, 1}}
	r = Compare(a, b)
	if r.OK() || r.MinCosine > -0.99 {
		t.Errorf("different: %+v", r)
	}
	if r := Compare(nil, nil); r.MeanCosine != 0 {
		t.Errorf("empty: %+v", r)
	}
	if r := Compare([][]float32{{0, 0}}, [][]float32{{1, 0}}); r.MinCosine != 0 {
		t.Errorf("zero vector: %+v", r)
	}
}
