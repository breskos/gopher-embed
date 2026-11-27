//go:build darwin || linux || freebsd || netbsd || openbsd || dragonfly

package fileformat

import (
	"os"
	"syscall"
)

// mapReadOnly maps the whole file read-only. ok is false if it cannot be
// mapped; the caller then reads it instead.
func mapReadOnly(path string) (b []byte, release func() error, ok bool) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, false
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || st.Size() <= 0 || st.Size() > int64(maxInt) {
		return nil, nil, false
	}
	b, err = syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, nil, false
	}
	return b, func() error { return syscall.Munmap(b) }, true
}
