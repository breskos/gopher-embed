// Command gopher-embed prepares model packages and runs embeddings from the
// command line (API-020 ff.).
//
// Only two commands access the network: fetch, and probe with -rerank when the
// reranker is not in the -root directory yet (LP-7). Both use package fetch.
package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "dev"

const usage = `gopher-embed – text embeddings in pure Go

Usage:
  gopher-embed <command> [flags] [arguments]

Commands:
  fetch [<repo>]      download a model from Hugging Face into a model package
                      (default: intfloat/multilingual-e5-small)
  manifest <dir>      write manifest.json for model files that are already local
  embed <package>     read texts (one per line) from stdin, write JSON lines
  quantize <pkg> <dst> write an int8 copy of a package and report its quality
  bench <package>     measure load time, memory, latency and throughput
  probe [flags]       measure embedding and reranking speed on fixed workloads
  index <pkg> <index> build an index from JSON lines on stdin
  search <index> <pkg> "query"  search an index
  inspect <index>     show model, namespaces and sizes of an index
  version             print the version

Run "gopher-embed <command> -h" for the flags of a command.
Planned (docs/11-roadmap.md): verify.
`

type env struct {
	stdin          io.Reader
	stdout, stderr io.Writer
	getenv         func(string) string
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], env{os.Stdin, os.Stdout, os.Stderr, os.Getenv}))
}

func run(ctx context.Context, args []string, e env) int {
	if len(args) == 0 {
		fmt.Fprint(e.stderr, usage)
		return 2
	}
	var err error
	switch args[0] {
	case "version":
		fmt.Fprintln(e.stdout, version)
		return 0
	case "help", "-h", "-help", "--help":
		fmt.Fprint(e.stdout, usage)
		return 0
	case "fetch":
		err = cmdFetch(ctx, args[1:], e)
	case "manifest":
		err = cmdManifest(args[1:], e)
	case "embed":
		err = cmdEmbed(ctx, args[1:], e)
	case "probe":
		err = cmdProbe(ctx, args[1:], e)
	case "index":
		err = cmdIndex(ctx, args[1:], e)
	case "search":
		err = cmdSearch(ctx, args[1:], e)
	case "inspect":
		err = cmdInspect(args[1:], e)
	case "bench":
		err = cmdBench(ctx, args[1:], e)
	case "quantize":
		err = cmdQuantize(ctx, args[1:], e)
	default:
		fmt.Fprintf(e.stderr, "gopher-embed: unknown command %q\n\n%s", args[0], usage)
		return 2
	}
	if err != nil {
		if err == errUsage {
			return 2
		}
		fmt.Fprintf(e.stderr, "gopher-embed %s: %v\n", args[0], err)
		return 1
	}
	return 0
}

// errUsage means the flag package already printed a usage message.
var errUsage = fmt.Errorf("usage")

// prefixFlags collects repeated -prefix role=text flags.
type prefixFlags map[string]string

func (p prefixFlags) String() string { return fmt.Sprint(map[string]string(p)) }

func (p prefixFlags) Set(s string) error {
	role, text, ok := strings.Cut(s, "=")
	if !ok || role == "" {
		return fmt.Errorf("want role=text, got %q", s)
	}
	p[role] = text
	return nil
}
