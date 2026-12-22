package stats_test

import (
	"fmt"
	"time"

	"github.com/breskos/gopher-embed/stats"
)

func ExampleRecorder() {
	r := stats.NewRecorder(stats.Window)
	r.Record("embed", 4, 20*time.Millisecond)
	r.Record("embed", 4, 20*time.Millisecond)
	op := r.Snapshot().Ops[0]
	fmt.Println(op.Name, op.Calls, op.Items, op.P50, op.ItemsPerSecond)
	// Output: embed 2 8 20ms 200
}
