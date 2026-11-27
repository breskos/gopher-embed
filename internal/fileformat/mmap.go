package fileformat

// MapFile reads a complete file like DecodeFile, but maps it into memory
// where the operating system allows it (ENC-013): the payload then shares
// the page cache instead of being copied to the heap. unmap releases the
// mapping; the payload must not be used afterwards. If the file cannot be
// mapped (other systems, empty files), MapFile falls back to DecodeFile and
// unmap is nil. The mapping is read-only: writing to the payload crashes.
func MapFile(path string, kind Kind) (hdr Header, payload []byte, unmap func() error, err error) {
	if b, release, ok := mapReadOnly(path); ok {
		hdr, payload, err = decodeBytes(b, kind)
		if err != nil {
			release()
			return hdr, nil, nil, err
		}
		return hdr, payload, release, nil
	}
	hdr, payload, err = DecodeFile(path, kind)
	return hdr, payload, nil, err
}
