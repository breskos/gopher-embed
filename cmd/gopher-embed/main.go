// Command gopher-embed prepares model packages and runs embeddings, searches
// and benchmarks from the command line (API-020 ff.).
//
// It is the only part of gopher-embed that may access the network, and only
// for the explicit fetch command (LP-7).
//
// Status: commands are added with the milestones in docs/11-roadmap.md.
package main

import (
	"fmt"
	"io"
	"os"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "dev"

const usage = `gopher-embed – text embeddings in pure Go

Usage:
  gopher-embed <command> [arguments]

Commands:
  version   print the version

Planned (see docs/11-roadmap.md): fetch, embed, quantize, bench, search,
inspect, verify.
`

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	switch args[0] {
	case "version":
		fmt.Fprintln(stdout, version)
		return 0
	case "help", "-h", "-help", "--help":
		fmt.Fprint(stdout, usage)
		return 0
	default:
		fmt.Fprintf(stderr, "gopher-embed: unknown command %q\n\n%s", args[0], usage)
		return 2
	}
}
