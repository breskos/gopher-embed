package match

import "unicode/utf8"

// ColognePhonetic returns the Kölner Phonetik code of s (MAT-012): German
// words that sound alike get the same digits ("Meier", "Mayer" and "Maier"
// give "67"). Case and accents are ignored, ä, ö and ü are vowels and ß is
// s; other characters are skipped.
func ColognePhonetic(s string) string {
	letters := make([]byte, 0, len(s))
	for _, r := range s {
		switch r {
		case 'ä', 'ö', 'ü', 'Ä', 'Ö', 'Ü':
			letters = append(letters, '@') // a vowel that is no context
			continue
		case 'ß', 'ẞ':
			letters = append(letters, 's')
			continue
		}
		if r >= utf8.RuneSelf {
			r = foldRune(r)
		} else if 'A' <= r && r <= 'Z' {
			r += 'a' - 'A'
		}
		if 'a' <= r && r <= 'z' {
			letters = append(letters, byte(r))
		}
	}
	codes := make([]byte, 0, len(letters)+2)
	for i, c := range letters {
		var prev, next byte
		if i > 0 {
			prev = letters[i-1]
		}
		if i+1 < len(letters) {
			next = letters[i+1]
		}
		switch c {
		case 'a', 'e', 'i', 'j', 'o', 'u', 'y', '@':
			codes = append(codes, '0')
		case 'h':
			// no code
		case 'b':
			codes = append(codes, '1')
		case 'p':
			if next == 'h' {
				codes = append(codes, '3')
			} else {
				codes = append(codes, '1')
			}
		case 'd', 't':
			if next == 'c' || next == 's' || next == 'z' {
				codes = append(codes, '8')
			} else {
				codes = append(codes, '2')
			}
		case 'f', 'v', 'w':
			codes = append(codes, '3')
		case 'g', 'k', 'q':
			codes = append(codes, '4')
		case 'c':
			switch {
			case i == 0 && in(next, "ahkloqrux"):
				codes = append(codes, '4')
			case i == 0:
				codes = append(codes, '8')
			case prev == 's' || prev == 'z':
				codes = append(codes, '8')
			case in(next, "ahkoqux"):
				codes = append(codes, '4')
			default:
				codes = append(codes, '8')
			}
		case 'x':
			if prev == 'c' || prev == 'k' || prev == 'q' {
				codes = append(codes, '8')
			} else {
				codes = append(codes, '4', '8')
			}
		case 'l':
			codes = append(codes, '5')
		case 'm', 'n':
			codes = append(codes, '6')
		case 'r':
			codes = append(codes, '7')
		case 's', 'z':
			codes = append(codes, '8')
		}
	}
	out := make([]byte, 0, len(codes))
	for i, c := range codes {
		if i > 0 && c == codes[i-1] {
			continue
		}
		if c == '0' && i > 0 {
			continue
		}
		out = append(out, c)
	}
	return string(out)
}

func in(c byte, set string) bool {
	for i := 0; i < len(set); i++ {
		if set[i] == c {
			return true
		}
	}
	return false
}
