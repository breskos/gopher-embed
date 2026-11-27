package index

import (
	"context"
	"fmt"
	"iter"
)

// Document is a source text of an index entry (LP-5: indexes are derived
// data and can be rebuilt from their documents at any time).
type Document struct {
	Namespace string
	ID        string
	Text      string
	Meta      Metadata
}

// Encoder turns document texts into vectors. embed.Model implements it;
// the interface keeps this package independent of the model packages
// (LP-6).
type Encoder interface {
	EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error)
	ModelID() string
	Dim() int
}

// RebuildOptions configure Rebuild.
type RebuildOptions struct {
	// Storage, KeepFloat and CompactRatio of the new index; ModelID and Dim
	// come from the encoder.
	Storage      Storage
	KeepFloat    bool
	CompactRatio float64
	// BatchSize is the number of texts per EmbedDocuments call; 0 means 64.
	BatchSize int
	// Progress, if set, is called after every batch with the number of
	// documents processed so far.
	Progress func(done int)
}

// Rebuild creates a new index from documents and an encoder (IDX-043). It
// stops with ctx.Err() when ctx is cancelled. The model ID of the encoder
// becomes the model ID of the index.
func Rebuild(ctx context.Context, enc Encoder, docs iter.Seq[Document], opts RebuildOptions) (*Index, error) {
	ix, err := New(Options{ModelID: enc.ModelID(), Dim: enc.Dim(), Storage: opts.Storage,
		KeepFloat: opts.KeepFloat, CompactRatio: opts.CompactRatio})
	if err != nil {
		return nil, err
	}
	size := opts.BatchSize
	if size <= 0 {
		size = 64
	}
	var batch []Document
	done := 0
	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		texts := make([]string, len(batch))
		for i, d := range batch {
			texts[i] = d.Text
		}
		vecs, err := enc.EmbedDocuments(ctx, texts)
		if err != nil {
			return err
		}
		if len(vecs) != len(batch) {
			return fmt.Errorf("index: encoder returned %d vectors for %d texts", len(vecs), len(batch))
		}
		for i, d := range batch {
			if err := ix.Upsert(d.Namespace, Entry{ID: d.ID, Vector: vecs[i], Meta: d.Meta}); err != nil {
				return fmt.Errorf("document %s/%s: %w", d.Namespace, d.ID, err)
			}
		}
		done += len(batch)
		batch = batch[:0]
		if opts.Progress != nil {
			opts.Progress(done)
		}
		return nil
	}
	for d := range docs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		batch = append(batch, d)
		if len(batch) == size {
			if err := flush(); err != nil {
				return nil, err
			}
		}
	}
	if err := flush(); err != nil {
		return nil, err
	}
	return ix, nil
}
