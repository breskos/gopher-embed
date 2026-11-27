package index

import (
	"fmt"
	"slices"
	"strings"
	"time"
)

// Kind is the type of a metadata value (IDX-002).
type Kind uint8

// Metadata kinds. There is no arbitrary JSON: every value has one of these
// types, so filters and the file format stay simple and exact.
const (
	KindString Kind = iota + 1
	KindInt
	KindFloat
	KindTime
	KindBool
	KindTags
)

func (k Kind) String() string {
	switch k {
	case KindString:
		return "string"
	case KindInt:
		return "int"
	case KindFloat:
		return "float"
	case KindTime:
		return "time"
	case KindBool:
		return "bool"
	case KindTags:
		return "tags"
	}
	return fmt.Sprintf("Kind(%d)", k)
}

// Value is a typed metadata value. Create it with String, Int, Float,
// Time, Bool or Tags. The zero Value is invalid.
type Value struct {
	kind Kind
	s    string
	i    int64 // int, time (Unix nanoseconds), bool (0/1)
	f    float64
	tags []string
}

// String returns a string value.
func String(s string) Value { return Value{kind: KindString, s: s} }

// Int returns an integer value.
func Int(i int64) Value { return Value{kind: KindInt, i: i} }

// Float returns a floating-point value.
func Float(f float64) Value { return Value{kind: KindFloat, f: f} }

// Time returns a timestamp value with nanosecond precision. The location is
// not stored; times compare as instants (simulation time works as well as
// wall-clock time).
func Time(t time.Time) Value { return Value{kind: KindTime, i: t.UnixNano()} }

// Bool returns a boolean value.
func Bool(b bool) Value {
	v := Value{kind: KindBool}
	if b {
		v.i = 1
	}
	return v
}

// Tags returns a list of strings, for example topics or participants. The
// tags are copied, sorted and deduplicated.
func Tags(tags ...string) Value {
	t := slices.Clone(tags)
	slices.Sort(t)
	return Value{kind: KindTags, tags: slices.Compact(t)}
}

// Kind returns the type of v.
func (v Value) Kind() Kind { return v.kind }

// Str returns the string of a KindString value.
func (v Value) Str() string { return v.s }

// IntValue returns the integer of a KindInt value.
func (v Value) IntValue() int64 { return v.i }

// FloatValue returns the number of a KindFloat value, or of a KindInt
// value converted to float64.
func (v Value) FloatValue() float64 {
	if v.kind == KindInt {
		return float64(v.i)
	}
	return v.f
}

// TimeValue returns the time of a KindTime value (in UTC).
func (v Value) TimeValue() time.Time { return time.Unix(0, v.i).UTC() }

// BoolValue returns the boolean of a KindBool value.
func (v Value) BoolValue() bool { return v.i != 0 }

// TagsValue returns a copy of the tags of a KindTags value.
func (v Value) TagsValue() []string { return slices.Clone(v.tags) }

// HasTag reports whether a KindTags value contains tag.
func (v Value) HasTag(tag string) bool {
	_, found := slices.BinarySearch(v.tags, tag)
	return v.kind == KindTags && found
}

// Equal reports whether two values have the same kind and content. Int
// and Float values are equal if they are numerically equal.
func (v Value) Equal(w Value) bool {
	if c, ok := compare(v, w); ok {
		return c == 0
	}
	if v.kind != w.kind {
		return false
	}
	switch v.kind {
	case KindBool:
		return v.i == w.i
	case KindTags:
		return slices.Equal(v.tags, w.tags)
	}
	return false
}

func (v Value) String() string {
	switch v.kind {
	case KindString:
		return fmt.Sprintf("%q", v.s)
	case KindInt:
		return fmt.Sprint(v.i)
	case KindFloat:
		return fmt.Sprint(v.f)
	case KindTime:
		return v.TimeValue().Format(time.RFC3339Nano)
	case KindBool:
		return fmt.Sprint(v.BoolValue())
	case KindTags:
		return "[" + strings.Join(v.tags, " ") + "]"
	}
	return "<invalid>"
}

func (v Value) numeric() bool { return v.kind == KindInt || v.kind == KindFloat }

// compare orders two values of comparable kinds: strings, times, and
// numbers (int and float mixed). ok is false for other combinations.
func compare(a, b Value) (int, bool) {
	switch {
	case a.numeric() && b.numeric():
		if a.kind == KindInt && b.kind == KindInt {
			return cmpOrdered(a.i, b.i), true
		}
		return cmpOrdered(a.FloatValue(), b.FloatValue()), true
	case a.kind == KindString && b.kind == KindString:
		return strings.Compare(a.s, b.s), true
	case a.kind == KindTime && b.kind == KindTime:
		return cmpOrdered(a.i, b.i), true
	}
	return 0, false
}

func cmpOrdered[T int64 | float64](a, b T) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// Metadata maps field names to typed values.
type Metadata map[string]Value

// Clone returns a deep copy.
func (m Metadata) Clone() Metadata {
	if m == nil {
		return nil
	}
	out := make(Metadata, len(m))
	for k, v := range m {
		v.tags = slices.Clone(v.tags)
		out[k] = v
	}
	return out
}

func (m Metadata) validate() error {
	for k, v := range m {
		if v.kind < KindString || v.kind > KindTags {
			return fmt.Errorf("%w: metadata field %q has no type (use index.String, index.Int, …)", ErrInvalid, k)
		}
		if k == "" {
			return fmt.Errorf("%w: empty metadata field name", ErrInvalid)
		}
	}
	return nil
}
