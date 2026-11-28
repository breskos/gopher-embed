package stats

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestRecordTotalsAndWindow(t *testing.T) {
	r := NewRecorder(3)
	r.Record("embed", 2, 10*time.Millisecond)
	r.Record("embed", 4, 30*time.Millisecond)
	r.Record("embed", 1, 20*time.Millisecond)
	r.Record("embed", 1, 40*time.Millisecond) // pushes out the first call

	s := r.Snapshot()
	if len(s.Ops) != 1 {
		t.Fatalf("ops %d", len(s.Ops))
	}
	op := s.Ops[0]
	if op.Calls != 4 || op.Items != 8 || op.Total != 100*time.Millisecond {
		t.Errorf("totals: %+v", op)
	}
	if op.WindowCalls != 3 {
		t.Errorf("window calls %d, want 3", op.WindowCalls)
	}
	// Window holds 30, 20 and 40 ms over 6 items.
	if op.P50 != 30*time.Millisecond || op.P95 != 40*time.Millisecond {
		t.Errorf("p50 %v p95 %v", op.P50, op.P95)
	}
	if op.PerItem != 90*time.Millisecond/6 {
		t.Errorf("per item %v", op.PerItem)
	}
	want := 6 / (90 * time.Millisecond).Seconds()
	if diff := op.ItemsPerSecond - want; diff > 1e-6 || diff < -1e-6 {
		t.Errorf("items/s %v, want %v", op.ItemsPerSecond, want)
	}
}

func TestSnapshotSortedAndReset(t *testing.T) {
	r := NewRecorder(8)
	r.Record("rerank", 1, time.Millisecond)
	r.Record("embed", 1, time.Millisecond)
	s := r.Snapshot()
	if len(s.Ops) != 2 || s.Ops[0].Name != "embed" || s.Ops[1].Name != "rerank" {
		t.Fatalf("ops %+v", s.Ops)
	}
	if s.Runtime.GOMAXPROCS < 1 || s.Runtime.GOOS == "" {
		t.Errorf("runtime %+v", s.Runtime)
	}
	r.Reset()
	if n := len(r.Snapshot().Ops); n != 0 {
		t.Errorf("after reset %d ops", n)
	}
}

func TestNegativeItemsAndEmptyWindow(t *testing.T) {
	r := NewRecorder(0) // set to 1
	r.Record("x", -5, time.Millisecond)
	op := r.Snapshot().Ops[0]
	if op.Items != 0 || op.WindowCalls != 1 {
		t.Errorf("%+v", op)
	}
}

func TestTimeReturnsError(t *testing.T) {
	Reset()
	defer Reset()
	boom := errors.New("boom")
	if err := Time("embed", 3, func() error { return boom }); err != boom {
		t.Fatalf("got %v", err)
	}
	if op := Snapshot().Ops[0]; op.Calls != 1 || op.Items != 3 {
		t.Errorf("recorded %+v", op)
	}
}

func TestProbeSkipsWarmupAndRecordsRuns(t *testing.T) {
	Reset()
	defer Reset()
	calls := 0
	op, err := Probe(context.Background(), "fixed", 5, 4, func(context.Context) error {
		calls++
		time.Sleep(time.Millisecond)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if calls != 5 { // one warm-up plus four runs
		t.Errorf("calls %d, want 5", calls)
	}
	if op.Calls != 4 || op.Items != 20 {
		t.Errorf("probe result %+v", op)
	}
	found := false
	for _, o := range Snapshot().Ops {
		if o.Name == ProbePrefix+"fixed" && o.Calls == 4 {
			found = true
		}
	}
	if !found {
		t.Error("probe not recorded under probe:fixed")
	}
}

func TestProbeStopsOnError(t *testing.T) {
	boom := errors.New("boom")
	_, err := Probe(context.Background(), "bad", 1, 3, func(context.Context) error { return boom })
	if err != boom {
		t.Fatalf("got %v", err)
	}
}

func TestProbeCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := Probe(ctx, "cancelled", 1, 2, func(context.Context) error { return nil })
	if err == nil {
		t.Fatal("expected context error")
	}
}
