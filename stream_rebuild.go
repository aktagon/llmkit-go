package llmkit

import (
	"encoding/json"
	"strconv"
	"strings"

	internalproviders "github.com/aktagon/llmkit-go/v4/internal/providers"
)

// streamLimit is the 16 MiB ceiling on the bytes a stream may hold pending
// without completing an event, and on the bytes written to a rebuilt turn
// (ADR-111 TRB-006).
const streamLimit = 16 * 1024 * 1024

// turnRebuilder applies a wire shape's turn-rebuild rows to the data frames
// of one stream and writes the one-shot body they add up to (ADR-111
// TRB-002, TRB-003). It splices the raw JSON text of each value and never
// re-encodes one, so the provider's bytes reach the decoder and the replayed
//
// the rules are listed there.
type turnRebuilder struct {
	rows    []internalproviders.TurnRebuildRow
	root    *rbNode
	written int
}

func newTurnRebuilder(rows []internalproviders.TurnRebuildRow) *turnRebuilder {
	return &turnRebuilder{rows: rows, root: newRBObject()}
}

// feed applies every row to one data frame. event is the frame's event name,
// "" for the default; data is a JSON object's text.
func (r *turnRebuilder) feed(event, data string) error {
	for _, row := range r.rows {
		if row.Frame != "" && row.Frame != event {
			continue
		}
		if row.SlotKey == "" {
			raw, ok, err := resolveRaw(data, row.Source)
			if err != nil {
				return err
			}
			if raw = strings.TrimSpace(raw); !ok || raw == "null" {
				continue
			}
			if err := r.apply(row.Mode, row.Target, raw, ""); err != nil {
				return err
			}
			continue
		}
		arrPath, keyField := splitSlotPath(row.SlotKey)
		_, srcField := splitSlotPath(row.Source)
		arr, ok, err := resolveRaw(data, arrPath)
		if err != nil {
			return err
		}
		if arr = strings.TrimSpace(arr); !ok || !strings.HasPrefix(arr, "[") {
			continue
		}
		elems, err := jsonElements(arr)
		if err != nil {
			return err
		}
		for _, el := range elems {
			key, ok, err := resolveRaw(el, keyField)
			if err != nil {
				return err
			}
			key = strings.TrimSpace(key)
			if !ok {
				key = "null"
			}
			r.openSlot(row.Target, key)
			raw, ok, err := resolveRaw(el, srcField)
			if err != nil {
				return err
			}
			if raw = strings.TrimSpace(raw); !ok || raw == "null" {
				continue
			}
			if err := r.apply(row.Mode, row.Target, raw, key); err != nil {
				return err
			}
		}
	}
	return nil
}

// finish writes each unset row default and returns the body's text.
func (r *turnRebuilder) finish() ([]byte, error) {
	for _, row := range r.rows {
		if row.Default == "" || row.SlotKey != "" || r.has(row.Target) {
			continue
		}
		if err := r.apply(internalproviders.RebuildSetOnce, row.Target, row.Default, ""); err != nil {
			return nil, err
		}
	}
	var b strings.Builder
	r.root.write(&b)
	return []byte(b.String()), nil
}

func (r *turnRebuilder) count(n int) error {
	r.written += n
	if r.written > streamLimit {
		return &StreamError{Kind: StreamTooLarge, Message: "rebuilt turn exceeds " + strconv.Itoa(streamLimit) + " bytes"}
	}
	return nil
}

func (r *turnRebuilder) apply(mode internalproviders.TurnRebuildMode, target, raw, slot string) error {
	parent, key := r.parent(target, slot, true)
	if parent == nil {
		return malformed(target + ": the body already holds another value on this path")
	}
	old := parent.get(key)
	switch mode {
	case internalproviders.RebuildSetOnce:
		if old != nil {
			if old.kind == rbRaw && old.raw == raw {
				return nil
			}
			return malformed(target + ": " + old.text() + " then " + raw)
		}
		if err := r.count(len(raw)); err != nil {
			return err
		}
		parent.set(key, &rbNode{kind: rbRaw, raw: raw})
	case internalproviders.RebuildAppendString:
		if len(raw) < 2 || raw[0] != '"' {
			return malformed(target + ": append of a non-string " + clip(raw, 20))
		}
		inner := raw[1 : len(raw)-1]
		if inner == "" {
			return nil
		}
		if old != nil && old.kind != rbStr {
			return malformed(target + ": append to a value that is not a string")
		}
		if err := r.count(len(inner)); err != nil {
			return err
		}
		if old == nil {
			old = &rbNode{kind: rbStr}
			parent.set(key, old)
		}
		old.parts = append(old.parts, inner)
	case internalproviders.RebuildFinalBody:
		if old != nil && old.kind == rbRaw {
			r.written -= len(old.raw)
		}
		if err := r.count(len(raw)); err != nil {
			return err
		}
		parent.set(key, &rbNode{kind: rbRaw, raw: raw})
	default:
		return malformed(target + ": unknown rebuild mode " + strconv.Itoa(int(mode)))
	}
	return nil
}

func (r *turnRebuilder) has(target string) bool {
	parent, key := r.parent(target, "", false)
	return parent != nil && parent.get(key) != nil
}

// parent returns the object holding the last segment of path, and that
// segment's name. A "[]" segment selects the slot keyed slot; "[0]" the one
// element of a list. With create false a missing node returns nil, as does a
// node of the wrong kind.
func (r *turnRebuilder) parent(path, slot string, create bool) (*rbNode, string) {
	segs := strings.Split(path, ".")
	node := r.root
	for _, seg := range segs[:len(segs)-1] {
		name, idx := pathSegment(seg)
		child := node.get(name)
		switch idx {
		case segPlain:
			if child == nil {
				if !create {
					return nil, ""
				}
				child = newRBObject()
				node.set(name, child)
			}
		case segSlots:
			if child == nil {
				if !create {
					return nil, ""
				}
				child = newRBSlots()
				node.set(name, child)
			}
			if child.kind != rbSlots {
				return nil, ""
			}
			s := child.get(slot)
			if s == nil {
				if !create {
					return nil, ""
				}
				s = newRBObject()
				child.set(slot, s)
			}
			child = s
		default: // [0]: only the first element is ever written.
			if child == nil {
				if !create {
					return nil, ""
				}
				child = &rbNode{kind: rbList, elem: newRBObject()}
				node.set(name, child)
			}
			if child.kind != rbList {
				return nil, ""
			}
			child = child.elem
		}
		if child.kind != rbObject {
			return nil, ""
		}
		node = child
	}
	return node, segs[len(segs)-1]
}

// openSlot opens the slot keyed slot in the slot array target names, so slots
// keep the order their keys first appeared in.
func (r *turnRebuilder) openSlot(target, slot string) {
	head, _ := splitSlotPath(target)
	parent, last := r.parent(head, "", true)
	if parent == nil {
		return
	}
	arr := parent.get(last)
	if arr == nil {
		arr = newRBSlots()
		parent.set(last, arr)
	}
	if arr.kind == rbSlots && arr.get(slot) == nil {
		arr.set(slot, newRBObject())
	}
}

// --- the body tree -----------------------------------------------------------

type rbKind int

const (
	rbObject rbKind = iota
	rbRaw
	rbStr
	rbList
	rbSlots
)

// rbNode is one node of the rebuilt body: an object or a slot array (keys in
// first-write order), a raw JSON value, an appended string, or a one-element
// list.
type rbNode struct {
	kind  rbKind
	keys  []string
	kids  map[string]*rbNode
	raw   string
	parts []string
	elem  *rbNode
}

func newRBObject() *rbNode { return &rbNode{kind: rbObject, kids: map[string]*rbNode{}} }
func newRBSlots() *rbNode  { return &rbNode{kind: rbSlots, kids: map[string]*rbNode{}} }

func (n *rbNode) get(key string) *rbNode {
	if n.kids == nil {
		return nil
	}
	return n.kids[key]
}

// set writes key, keeping its first position when it is already there.
func (n *rbNode) set(key string, v *rbNode) {
	if _, ok := n.kids[key]; !ok {
		n.keys = append(n.keys, key)
	}
	n.kids[key] = v
}

func (n *rbNode) text() string {
	var b strings.Builder
	n.write(&b)
	return b.String()
}

func (n *rbNode) write(b *strings.Builder) {
	switch n.kind {
	case rbObject:
		b.WriteByte('{')
		for i, k := range n.keys {
			if i > 0 {
				b.WriteByte(',')
			}
			// Keys are the table's target field names, plain ASCII
			// identifiers that need no escaping.
			b.WriteByte('"')
			b.WriteString(k)
			b.WriteString(`":`)
			n.kids[k].write(b)
		}
		b.WriteByte('}')
	case rbRaw:
		b.WriteString(n.raw)
	case rbStr:
		b.WriteByte('"')
		for _, p := range n.parts {
			b.WriteString(p)
		}
		b.WriteByte('"')
	case rbList:
		b.WriteByte('[')
		n.elem.write(b)
		b.WriteByte(']')
	case rbSlots:
		b.WriteByte('[')
		for i, k := range n.keys {
			if i > 0 {
				b.WriteByte(',')
			}
			n.kids[k].write(b)
		}
		b.WriteByte(']')
	}
}

// --- raw JSON spans ----------------------------------------------------------

const (
	segPlain = -2
	segSlots = -1
)

// pathSegment splits "a" into (a, segPlain), "a[]" into (a, segSlots) and
// "a[N]" into (a, N).
func pathSegment(seg string) (string, int) {
	if strings.HasSuffix(seg, "[]") {
		return seg[:len(seg)-2], segSlots
	}
	if i := strings.IndexByte(seg, '['); i >= 0 && strings.HasSuffix(seg, "]") {
		if n, err := strconv.Atoi(seg[i+1 : len(seg)-1]); err == nil {
			return seg[:i], n
		}
	}
	return seg, segPlain
}

// splitSlotPath splits "a.b[].c.d" into ("a.b", "c.d").
func splitSlotPath(path string) (string, string) {
	head, tail, _ := strings.Cut(path, "[].")
	return head, tail
}

// resolveRaw returns the raw text at a dot path with only [N] segments, and
// false when the path is absent.
func resolveRaw(text, path string) (string, bool, error) {
	if path == "" {
		return text, true, nil
	}
	cur := text
	for _, seg := range strings.Split(path, ".") {
		name, idx := pathSegment(seg)
		cur = strings.TrimSpace(cur)
		if !strings.HasPrefix(cur, "{") {
			return "", false, nil
		}
		members, err := jsonMembers(cur)
		if err != nil {
			return "", false, err
		}
		found := false
		for _, m := range members {
			if m.key == name {
				cur, found = m.raw, true
			}
		}
		if !found {
			return "", false, nil
		}
		if idx == segPlain {
			continue
		}
		cur = strings.TrimSpace(cur)
		if !strings.HasPrefix(cur, "[") || idx < 0 {
			return "", false, nil
		}
		items, err := jsonElements(cur)
		if err != nil {
			return "", false, err
		}
		if idx >= len(items) {
			return "", false, nil
		}
		cur = items[idx]
	}
	return cur, true, nil
}

type jsonMember struct {
	key string
	raw string
}

func malformed(detail string) error {
	return &StreamError{Kind: StreamMalformed, Message: detail}
}

func clip(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

var errTruncatedJSON = malformed("a frame holds truncated JSON")

func skipJSONSpace(t string, i int) int {
	for i < len(t) && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r') {
		i++
	}
	return i
}

func skipJSONString(t string, i int) (int, error) {
	for i++; i < len(t); i++ {
		switch t[i] {
		case '\\':
			i++
		case '"':
			return i + 1, nil
		}
	}
	return 0, errTruncatedJSON
}

func skipJSONValue(t string, i int) (int, error) {
	i = skipJSONSpace(t, i)
	if i >= len(t) {
		return 0, errTruncatedJSON
	}
	switch t[i] {
	case '"':
		return skipJSONString(t, i)
	case '{', '[':
		depth := 0
		for i < len(t) {
			switch t[i] {
			case '"':
				end, err := skipJSONString(t, i)
				if err != nil {
					return 0, err
				}
				i = end
				continue
			case '{', '[':
				depth++
			case '}', ']':
				depth--
				if depth == 0 {
					return i + 1, nil
				}
			}
			i++
		}
		return 0, errTruncatedJSON
	}
	j := i
	for j < len(t) && !strings.ContainsRune(",}] \t\n\r", rune(t[j])) {
		j++
	}
	return j, nil
}

// jsonMembers returns each member of the JSON object text t.
func jsonMembers(t string) ([]jsonMember, error) {
	var out []jsonMember
	i := skipJSONSpace(t, 0)
	if i >= len(t) || t[i] != '{' {
		return nil, errTruncatedJSON
	}
	i = skipJSONSpace(t, i+1)
	for i < len(t) && t[i] != '}' {
		kEnd, err := skipJSONString(t, i)
		if err != nil {
			return nil, err
		}
		var key string
		if err := json.Unmarshal([]byte(t[i:kEnd]), &key); err != nil {
			return nil, malformed("a frame holds an invalid object key")
		}
		i = skipJSONSpace(t, kEnd)
		if i >= len(t) || t[i] != ':' {
			return nil, errTruncatedJSON
		}
		vStart := skipJSONSpace(t, i+1)
		vEnd, err := skipJSONValue(t, vStart)
		if err != nil {
			return nil, err
		}
		if vEnd == vStart {
			return nil, errTruncatedJSON
		}
		out = append(out, jsonMember{key: key, raw: t[vStart:vEnd]})
		i = skipJSONSpace(t, vEnd)
		if i < len(t) && t[i] == ',' {
			i = skipJSONSpace(t, i+1)
		}
	}
	if i >= len(t) {
		return nil, errTruncatedJSON
	}
	return out, nil
}

// jsonElements returns each element of the JSON array text t.
func jsonElements(t string) ([]string, error) {
	var out []string
	i := skipJSONSpace(t, 0)
	if i >= len(t) || t[i] != '[' {
		return nil, errTruncatedJSON
	}
	i = skipJSONSpace(t, i+1)
	for i < len(t) && t[i] != ']' {
		end, err := skipJSONValue(t, i)
		if err != nil {
			return nil, err
		}
		if end == i {
			return nil, errTruncatedJSON
		}
		out = append(out, t[i:end])
		i = skipJSONSpace(t, end)
		if i < len(t) && t[i] == ',' {
			i = skipJSONSpace(t, i+1)
		}
	}
	if i >= len(t) {
		return nil, errTruncatedJSON
	}
	return out, nil
}
