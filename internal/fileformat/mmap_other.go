//go:build !(darwin || linux || freebsd || netbsd || openbsd || dragonfly)

package fileformat

// mapReadOnly is not available on this system; files are read instead.
func mapReadOnly(string) ([]byte, func() error, bool) { return nil, nil, false }
