package llmkit

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"

	internalproviders "github.com/aktagon/llmkit-go/v5/internal/providers"
	"github.com/aktagon/llmkit-go/v5/internal/sse"
)

// errStreamStopped ends a stream whose caller stopped reading it.
var errStreamStopped = fmt.Errorf("stream stopped by the caller: %w", context.Canceled)

// streamRead is what the stream reader returns.
type streamRead struct {
	// Usage and fields are read by the stream locators; both are zero when
	// the shape rebuilds the turn.
	Usage  Usage
	fields streamFields
	// body is the one-shot body rebuilt from the frames (ADR-111 TRB-004),
	// nil when the shape declares no turn-rebuild rows.
	body []byte
}

// doStreamPost sends a POST request and reads its SSE reply with readStream.
// A reply outside 200-299 is the provider's error.
func doStreamPost(ctx context.Context, client *http.Client, provider, url string, body []byte, headers map[string]string,
	streamCfg *internalproviders.StreamDef, rows []internalproviders.TurnRebuildRow, locs streamLocators, onText func(string) bool) (streamRead, error) {

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return streamRead{}, redactURLError(err)
	}

	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := client.Do(req)
	if err != nil {
		return streamRead{}, redactURLError(err)
	}
	// Closing the body on return cancels the read of a stream stopped early
	// (ADR-111 TRB-006).
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		data, _ := io.ReadAll(resp.Body)
		return streamRead{}, apiErrorFromReply(provider, noStep, resp.StatusCode, resp.Header, data)
	}
	return readStream(resp.Body, provider, streamCfg, rows, locs, onText)
}

// readStream is the one stream reader, shared by Text.Stream and Agent.Stream
// (ADR-111 TRB-001). It feeds the body to the vendored WHATWG parser, so SSE
// is read as the spec says: "data:" with or without a space, CR, LF or CRLF
// line ends, a leading BOM dropped, invalid UTF-8 as U+FFFD, and a trailing
// event with no blank line after it discarded (TRB-005).
//
// onText receives each text delta; false stops the stream. A data frame equal
// to the done signal, or the done event, ends the stream; a shape that
// declares either and ends without it is an incomplete StreamError. Past
// streamLimit bytes without a complete event the stream is too_large.
//
// With rows, every JSON data frame before the done signal is fed to the turn
// assembler, and the body it rebuilds is returned for the one-shot decoder.
// Without rows, usage and the locators are read from the frames, as before.
// An error event ends the stream with an *APIError of status 200 (TRB-007).
func readStream(body io.Reader, provider string, streamCfg *internalproviders.StreamDef, rows []internalproviders.TurnRebuildRow,
	locs streamLocators, onText func(string) bool) (streamRead, error) {

	var parser sse.RawSSEParser
	var rb *turnRebuilder
	if len(rows) > 0 {
		rb = newTurnRebuilder(rows)
	}
	st := streamState{
		provider:  provider,
		cfg:       streamCfg,
		locs:      locs,
		rb:        rb,
		onText:    onText,
		finishLoc: parseStreamFinishPath(locs.FinishReason),
		idLoc:     parseStreamFinishPath(locs.ID),
		modelLoc:  parseStreamFinishPath(locs.Model),
	}

	buf := make([]byte, 32*1024)
	pending := 0
	for !st.done {
		n, readErr := body.Read(buf)
		if n > 0 {
			// The parser holds every byte fed since the last dispatched
			// event; count them, and reset the count when Feed dispatches
			// (llmkit-sse ADR 0009 MEM-003).
			pending += n
			events := parser.Feed(buf[:n])
			if len(events) > 0 {
				pending = 0
			}
			for _, ev := range events {
				if err := st.event(ev); err != nil {
					parser.Abort()
					return streamRead{}, err
				}
				if st.done {
					break
				}
			}
			if !st.done && pending > streamLimit {
				parser.Abort()
				return streamRead{}, &StreamError{Kind: StreamTooLarge, Message: "more than " + strconv.Itoa(streamLimit) + " bytes arrived without a complete event"}
			}
		}
		if readErr == io.EOF {
			parser.Finish()
			break
		}
		if readErr != nil {
			parser.Abort()
			return streamRead{}, readErr
		}
	}

	if !st.done && (streamCfg.DoneSignal != "" || streamCfg.DoneEvent != "") {
		return streamRead{}, &StreamError{Kind: StreamIncomplete, Message: "the stream ended before its end-of-stream signal"}
	}
	out := streamRead{Usage: st.Usage, fields: st.fields}
	if rb != nil {
		rebuilt, err := rb.finish()
		if err != nil {
			return streamRead{}, err
		}
		out.body = rebuilt
	}
	return out, nil
}

// streamState is readStream's state between events.
type streamState struct {
	provider string
	cfg      *internalproviders.StreamDef
	locs     streamLocators
	rb       *turnRebuilder
	onText   func(string) bool

	finishLoc, idLoc, modelLoc streamLocator

	Usage  Usage
	fields streamFields
	done   bool
}

// event handles one dispatched SSE event.
func (st *streamState) event(ev sse.RawSSEEvent) error {
	cfg := st.cfg
	// The parser names an event without an event field "message"; llmkit's
	// stream facts name it "" (ADR-111 TRB-004).
	name := ev.Event
	if name == "message" {
		name = ""
	}
	data := ev.Data

	// [DONE] is the literal sentinel string, not JSON: stop before parsing.
	if cfg.DoneSignal != "" && data == cfg.DoneSignal {
		st.done = true
		return nil
	}

	var parsed map[string]any
	parseErr := json.Unmarshal([]byte(data), &parsed)

	if parseErr == nil {
		if apiErr := streamErrorEvent(st.provider, cfg, parsed, name, data); apiErr != nil {
			return apiErr
		}
		if st.rb != nil {
			if err := st.rb.feed(name, data); err != nil {
				return err
			}
		} else {
			st.readLocators(parsed, name)
		}
	}

	// The done event ends the stream once its frame is read (Anthropic's
	// message_stop).
	if cfg.UsesEventTypes && cfg.DoneEvent != "" && name == cfg.DoneEvent {
		st.done = true
		return nil
	}
	if parseErr != nil {
		return nil
	}

	if !cfg.UsesEventTypes || name == cfg.ContentEvent {
		if text := extractPath(parsed, cfg.DeltaTextPath); text != "" && text != "<nil>" {
			if !st.onText(text) {
				return errStreamStopped
			}
		}
	}
	return nil
}

// readLocators reads usage and the stream locators from one frame of a
// shape without turn-rebuild rows.
func (st *streamState) readLocators(parsed map[string]any, name string) {
	cfg := st.cfg
	if len(cfg.FinalEvents) > 0 {
		// The final event's body holds usage, finish reason, id and model;
		// no other frame is read for them.
		if slices.Contains(cfg.FinalEvents, name) {
			final := parsed
			if cfg.FinalBodyPath != "" {
				final, _ = parsed[cfg.FinalBodyPath].(map[string]any)
			}
			readFinalBody(final, cfg, st.locs, &st.Usage, &st.fields)
		}
		return
	}
	if v := st.finishLoc.read(parsed, name); v != "" && v != "FINISH_REASON_UNSPECIFIED" {
		st.fields.FinishReason = optString(v)
	}
	if v := st.idLoc.read(parsed, name); v != "" {
		st.fields.ID = optString(v)
	}
	if v := st.modelLoc.read(parsed, name); v != "" {
		st.fields.Model = optString(v)
	}
	// An event-typed stream carries usage on its usage event (Anthropic's
	// message_delta holds the cumulative input and output counts); a data-only
	// stream may carry it on any frame (OpenAI sends it in the last one).
	// Gate on REPORTED-ness, not magnitude: a stream carries its usage in one
	// late frame, so "present in this event" is the only correct test (ADR-081
	// AVAIL-001).
	if cfg.UsesEventTypes && name != cfg.UsageEvent {
		return
	}
	if v := optIntPath(parsed, cfg.UsageInputPath); v != nil {
		st.Usage.Input = v
	}
	if v := optIntPath(parsed, cfg.UsageOutputPath); v != nil {
		st.Usage.Output = v
	}
}
