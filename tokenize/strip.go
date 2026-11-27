package tokenize

import "strings"

// TrimSpacePython removes leading and trailing white space exactly like
// Python's str.strip(). sentence-transformers strips every text this way
// before tokenizing, so callers that want its embeddings must do the same.
// Python's notion of white space adds U+001C – U+001F to Go's unicode.IsSpace.
func TrimSpacePython(s string) string {
	return strings.TrimFunc(s, isPythonSpace)
}

func isPythonSpace(r rune) bool {
	switch {
	case r >= 0x09 && r <= 0x0D, r >= 0x1C && r <= 0x20, r == 0x85, r == 0xA0, r == 0x1680,
		r >= 0x2000 && r <= 0x200A, r == 0x2028, r == 0x2029, r == 0x202F, r == 0x205F, r == 0x3000:
		return true
	}
	return false
}
