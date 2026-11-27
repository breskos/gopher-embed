// Examples that combine gopher-embed with gopher-learn. This module has its
// own go.mod so that the library itself stays free of dependencies (API-030).
module github.com/breskos/gopher-embed/examples

go 1.24

require (
	github.com/breskos/gopher-embed v0.0.0
	github.com/breskos/gopher-learn v0.10.0
)

replace github.com/breskos/gopher-embed => ../
