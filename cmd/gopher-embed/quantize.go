package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-embed/embed"
	"github.com/breskos/gopher-embed/encoder"
	"github.com/breskos/gopher-embed/internal/qualityset"
)

// cmdQuantize writes an int8 copy of a float32 model package and reports
// its quality against the original (API-021, ENC-042, ENC-043).
func cmdQuantize(ctx context.Context, args []string, e env) error {
	fs := newFlagSet("quantize", e, "[flags] <package> <target>")
	force := fs.Bool("force", false, "overwrite a non-empty target directory")
	if err := parse(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return errUsage
	}
	src, dst := fs.Arg(0), fs.Arg(1)
	if entries, err := os.ReadDir(dst); err == nil && len(entries) > 0 && !*force {
		return fmt.Errorf("%s exists and is not empty (use -force to overwrite)", dst)
	}
	man, err := embed.ReadManifest(src)
	if err != nil {
		return err
	}
	if err := man.VerifyFiles(src); err != nil {
		return err
	}
	enc, err := encoder.Load(src)
	if err != nil {
		return err
	}
	if enc.Quantization() != encoder.Float32 {
		return fmt.Errorf("%s is already %s", src, enc.Quantization())
	}
	if err := os.MkdirAll(dst, 0o755); err != nil {
		return err
	}
	// Copy everything except the weights and the manifest.
	for name := range man.Files {
		if name == "model.safetensors" || name == encoder.GembFile {
			continue
		}
		if err := copyFile(filepath.Join(src, filepath.FromSlash(name)), filepath.Join(dst, filepath.FromSlash(name))); err != nil {
			return err
		}
	}
	q := enc.Quantize()
	if err := q.Save(filepath.Join(dst, encoder.GembFile)); err != nil {
		return err
	}
	qm, err := embed.CreateManifest(dst, man.Source, man.Prefixes, man.License)
	if err != nil {
		return err
	}
	st, _ := os.Stat(filepath.Join(dst, encoder.GembFile))
	fmt.Fprintf(e.stdout, "package %s: %s, weights %s\n", dst, qm.ID, humanBytes(st.Size()))

	// Quality report on the embedded German sentences.
	a, err := embed.Load(src)
	if err != nil {
		return err
	}
	b, err := embed.Load(dst)
	if err != nil {
		return err
	}
	texts := qualityset.Texts()
	va, err := a.Embed(ctx, texts, embed.Passage)
	if err != nil {
		return err
	}
	vb, err := b.Embed(ctx, texts, embed.Passage)
	if err != nil {
		return err
	}
	r := qualityset.Compare(va, vb)
	fmt.Fprintf(e.stdout, "quality on %d German sentences (ENC-042):\n", len(texts))
	fmt.Fprintf(e.stdout, "  mean cosine     %.5f  (≥ %.2f)\n", r.MeanCosine, qualityset.MinMeanCosine)
	fmt.Fprintf(e.stdout, "  minimum cosine  %.5f  (≥ %.2f)\n", r.MinCosine, qualityset.MinMinCosine)
	fmt.Fprintf(e.stdout, "  recall@10 loss  %.2f pp  (≤ %.0f pp)\n", 100*r.RecallLoss, 100*qualityset.MaxRecallLoss)
	if !r.OK() {
		return fmt.Errorf("the quantized model misses the quality limits; it was written but should not be used")
	}
	return nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}
