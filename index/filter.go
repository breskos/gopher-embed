package index

import "strings"

// Filter selects entries by metadata during the search (IDX-012). Build it
// with Eq, Ne, Lt, Le, Gt, Ge, In, HasTag, Exists, And, Or and Not.
//
// Comparisons with a missing field or a value of an incomparable kind are
// false; Ne is the negation of Eq and therefore true for a missing field.
// Int and Float compare numerically.
type Filter interface {
	match(Metadata) bool
	String() string
}

type cmpOp int

const (
	opEq cmpOp = iota
	opLt
	opLe
	opGt
	opGe
)

type cmpFilter struct {
	field string
	op    cmpOp
	v     Value
}

func (f cmpFilter) match(m Metadata) bool {
	got, ok := m[f.field]
	if !ok {
		return false
	}
	if f.op == opEq {
		return got.Equal(f.v)
	}
	c, ok := compare(got, f.v)
	if !ok {
		return false
	}
	switch f.op {
	case opLt:
		return c < 0
	case opLe:
		return c <= 0
	case opGt:
		return c > 0
	default:
		return c >= 0
	}
}

func (f cmpFilter) String() string {
	return f.field + " " + [...]string{"==", "<", "<=", ">", ">="}[f.op] + " " + f.v.String()
}

// Eq matches entries whose field equals v.
func Eq(field string, v Value) Filter { return cmpFilter{field, opEq, v} }

// Ne matches entries whose field is missing or differs from v.
func Ne(field string, v Value) Filter { return Not(Eq(field, v)) }

// Lt matches entries whose field is less than v.
func Lt(field string, v Value) Filter { return cmpFilter{field, opLt, v} }

// Le matches entries whose field is less than or equal to v.
func Le(field string, v Value) Filter { return cmpFilter{field, opLe, v} }

// Gt matches entries whose field is greater than v.
func Gt(field string, v Value) Filter { return cmpFilter{field, opGt, v} }

// Ge matches entries whose field is greater than or equal to v.
func Ge(field string, v Value) Filter { return cmpFilter{field, opGe, v} }

// In matches entries whose field equals one of vs.
func In(field string, vs ...Value) Filter {
	fs := make([]Filter, len(vs))
	for i, v := range vs {
		fs[i] = Eq(field, v)
	}
	return orFilter(fs)
}

type tagFilter struct{ field, tag string }

func (f tagFilter) match(m Metadata) bool { v, ok := m[f.field]; return ok && v.HasTag(f.tag) }
func (f tagFilter) String() string        { return f.field + " has " + f.tag }

// HasTag matches entries whose Tags field contains tag.
func HasTag(field, tag string) Filter { return tagFilter{field, tag} }

type existsFilter string

func (f existsFilter) match(m Metadata) bool { _, ok := m[string(f)]; return ok }
func (f existsFilter) String() string        { return "exists " + string(f) }

// Exists matches entries that have the field.
func Exists(field string) Filter { return existsFilter(field) }

type andFilter []Filter

func (fs andFilter) match(m Metadata) bool {
	for _, f := range fs {
		if !f.match(m) {
			return false
		}
	}
	return true
}

func (fs andFilter) String() string { return join("and", fs) }

type orFilter []Filter

func (fs orFilter) match(m Metadata) bool {
	for _, f := range fs {
		if f.match(m) {
			return true
		}
	}
	return false
}

func (fs orFilter) String() string { return join("or", fs) }

func join(op string, fs []Filter) string {
	parts := make([]string, len(fs))
	for i, f := range fs {
		parts[i] = f.String()
	}
	return "(" + strings.Join(parts, " "+op+" ") + ")"
}

// And matches entries that match all filters (all entries if none).
func And(fs ...Filter) Filter { return andFilter(fs) }

// Or matches entries that match at least one filter (none if empty).
func Or(fs ...Filter) Filter { return orFilter(fs) }

type notFilter struct{ f Filter }

func (n notFilter) match(m Metadata) bool { return !n.f.match(m) }
func (n notFilter) String() string        { return "not " + n.f.String() }

// Not negates a filter.
func Not(f Filter) Filter { return notFilter{f} }
