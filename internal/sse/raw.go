// Package sse is the WHATWG raw SSE parser. It is stateful, byte-fed, and
// uses only the standard library.
//
// This file imports nothing from the rest of the module, so another project
// can copy it unchanged. It builds with Go 1.23.
package sse

import (
	"bytes"
	"strconv"
	"unicode/utf8"
)

// RawSSEEvent is one event that Feed emits after a blank-line dispatch.
type RawSSEEvent struct {
	Event       string
	Data        string
	LastEventID string
	// Retry is nil unless a valid retry field arrived since the previous
	// dispatch.
	Retry *uint64
}

// TerminalState is the parser's state after Finish or Abort.
type TerminalState string

const (
	TerminalEOF     TerminalState = "eof"
	TerminalAborted TerminalState = "aborted"
	// TerminalFailed is reserved for target-level unrecoverable failures. The
	//
	// sse:parserReachable false.
	TerminalFailed TerminalState = "failed"
)

// MaxRetry is the largest retry value every target represents exactly:
// 2^53-1, the ceiling of TypeScript's number. Above it all targets drop the
//
// sse:RawSseEventShape; this is a restatement by hand.
const MaxRetry uint64 = 9_007_199_254_740_991

// RawSSEParser is a stateful WHATWG raw SSE parser. The zero value is ready to
// use. Feed it arbitrary byte chunks, end the stream with Finish or Abort, and
// call Reset to decode a new stream with the same value.
//
// A RawSSEParser is not safe for concurrent use. Call its methods from one
// goroutine at a time; the TLA+ model assumes it (ADR 0006).
//
// The parser sets no memory ceiling, and the caller owns it. The line buffer
// is drained only by a line terminator and the data buffer only by a blank
// line. Count bytes fed, reset the count whenever Feed returns events, and
// call Abort past your ceiling (ADR 0009).
type RawSSEParser struct {
	dec utf8Decoder

	bomChecked bool
	pendingCR  bool
	line       []byte

	eventType    []byte
	data         []byte
	lastEventID  string
	retryValue   uint64
	retryChanged bool

	terminal TerminalState
}

// Feed decodes a chunk of bytes and returns the events completed by blank-line
// dispatch during this call. It returns nil for empty input and for input that
// arrives after the parser terminated.
func (p *RawSSEParser) Feed(chunk []byte) []RawSSEEvent {
	if p.terminal != "" || len(chunk) == 0 {
		return nil
	}
	var events []RawSSEEvent
	emit := func(r rune) { p.consume(r, &events) }
	for _, b := range chunk {
		p.dec.feed(b, emit)
	}
	return events
}

// Finish marks the end of input. Pending data without a final blank line is
// discarded, as WHATWG requires. Later calls return the first terminal state.
func (p *RawSSEParser) Finish() TerminalState {
	if p.terminal != "" {
		return p.terminal
	}
	p.dec = utf8Decoder{}
	p.terminal = TerminalEOF
	return p.terminal
}

// Abort ends the stream at the consumer's request. Later calls return the
// first terminal state.
func (p *RawSSEParser) Abort() TerminalState {
	if p.terminal != "" {
		return p.terminal
	}
	p.terminal = TerminalAborted
	return p.terminal
}

// Reset clears all state so the parser can decode a new stream.
func (p *RawSSEParser) Reset() {
	*p = RawSSEParser{}
}

func (p *RawSSEParser) consume(r rune, events *[]RawSSEEvent) {
	if !p.bomChecked {
		p.bomChecked = true
		if r == '\uFEFF' {
			return
		}
	}
	if p.pendingCR {
		p.pendingCR = false
		if r == '\n' {
			return
		}
	}
	switch r {
	case '\r':
		p.pendingCR = true
		p.flushLine(events)
	case '\n':
		p.flushLine(events)
	default:
		p.line = utf8.AppendRune(p.line, r)
	}
}

func (p *RawSSEParser) flushLine(events *[]RawSSEEvent) {
	line := p.line
	p.line = p.line[:0]

	if len(line) == 0 {
		p.dispatch(events)
		return
	}
	if line[0] == ':' {
		return
	}

	name, value := line, []byte(nil)
	if i := bytes.IndexByte(line, ':'); i >= 0 {
		name, value = line[:i], line[i+1:]
		if len(value) > 0 && value[0] == ' ' {
			value = value[1:]
		}
	}

	switch string(name) {
	case "data":
		p.data = append(p.data, value...)
		p.data = append(p.data, '\n')
	case "event":
		p.eventType = append(p.eventType[:0], value...)
	case "id":
		if bytes.IndexByte(value, 0) < 0 {
			p.lastEventID = string(value)
		}
	case "retry":
		if len(value) == 0 || !allASCIIDigits(value) {
			return
		}
		n, err := strconv.ParseUint(string(value), 10, 64)
		if err == nil && n <= MaxRetry {
			p.retryValue = n
			p.retryChanged = true
		}
	}
}

func (p *RawSSEParser) dispatch(events *[]RawSSEEvent) {
	if len(p.data) == 0 {
		p.eventType = p.eventType[:0]
		return
	}
	data := p.data
	if data[len(data)-1] == '\n' {
		data = data[:len(data)-1]
	}
	ev := RawSSEEvent{
		Event:       "message",
		Data:        string(data),
		LastEventID: p.lastEventID,
	}
	if len(p.eventType) > 0 {
		ev.Event = string(p.eventType)
	}
	if p.retryChanged {
		retry := p.retryValue
		ev.Retry = &retry
	}
	*events = append(*events, ev)

	p.data = p.data[:0]
	p.eventType = p.eventType[:0]
	p.retryChanged = false
}

func allASCIIDigits(b []byte) bool {
	for _, c := range b {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// utf8Decoder is the WHATWG Encoding Standard's streaming UTF-8 decoder. It
// replaces each maximal ill-formed subpart with one U+FFFD, as the Rust and
// TypeScript targets do. The standard library's utf8.DecodeRune replaces each
// bad byte on its own, so a truncated three-byte sequence would produce two
// replacement characters there and one here.
//
// The zero value is the initial state. A sequence left incomplete at the end
// of a chunk carries over to the next one.
type utf8Decoder struct {
	codePoint rune
	seen      int
	needed    int
	lower     byte
	upper     byte
}

func (d *utf8Decoder) feed(b byte, emit func(rune)) {
	if d.needed == 0 {
		switch {
		case b <= 0x7F:
			emit(rune(b))
		case b >= 0xC2 && b <= 0xDF:
			d.start(1, rune(b&0x1F), 0x80, 0xBF)
		case b >= 0xE0 && b <= 0xEF:
			lower, upper := byte(0x80), byte(0xBF)
			if b == 0xE0 {
				lower = 0xA0
			} else if b == 0xED {
				upper = 0x9F
			}
			d.start(2, rune(b&0x0F), lower, upper)
		case b >= 0xF0 && b <= 0xF4:
			lower, upper := byte(0x80), byte(0xBF)
			if b == 0xF0 {
				lower = 0x90
			} else if b == 0xF4 {
				upper = 0x8F
			}
			d.start(3, rune(b&0x07), lower, upper)
		default:
			emit(utf8.RuneError)
		}
		return
	}

	if b < d.lower || b > d.upper {
		// The byte ends the ill-formed subpart and is read again as the
		// start of a new sequence.
		*d = utf8Decoder{}
		emit(utf8.RuneError)
		d.feed(b, emit)
		return
	}

	d.lower, d.upper = 0x80, 0xBF
	d.codePoint = d.codePoint<<6 | rune(b&0x3F)
	d.seen++
	if d.seen == d.needed {
		r := d.codePoint
		*d = utf8Decoder{}
		emit(r)
	}
}

func (d *utf8Decoder) start(needed int, codePoint rune, lower, upper byte) {
	d.needed = needed
	d.codePoint = codePoint
	d.lower = lower
	d.upper = upper
}
