package llmkit

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// APIError represents a provider API error.
type APIError struct {
	Provider string
	// StatusCode is the HTTP status of the reply. An error that arrived inside
	// a successful reply or a stream carries that reply's status.
	StatusCode int
	// Type is the provider's error type, for example "rate_limit_error";
	// empty when the reply named none.
	Type string
	// Reason is the provider's error reason, for example "API_KEY_INVALID";
	// empty when the reply named none.
	Reason string
	// Message is the provider's message text. When no message can be read from
	// the reply it is "HTTP " and the status, for example "HTTP 502"; it is
	// never the reply body.
	Message string
	// Body is the reply body as received; empty when the error has no HTTP
	// reply behind it. A body can repeat parts of the request, so Error does
	// not print it.
	Body string
	// Retryable is the provider's own answer when the reply carries one,
	// otherwise true for status 429 and for 500 and above.
	Retryable bool
	// RetryAfter is the wait the reply named before a retry. It is nil when
	// the reply named none; a zero wait means the provider said to retry now.
	RetryAfter *time.Duration
	// Hint names the stated catalogue facts a rejected request for a listed
	// model contradicts, for example "catalogue: heygen/heygen-video-1 lists
	// no last frame". It is set only on a 400 or 422 reply; empty otherwise.
	Hint string
	// Step names the request the error answers when the call can send more
	// than one kind of request: a video, transcription or batch job, or a
	// file upload. A video Wait, for example, sends a status check, then for
	// some providers a file lookup, a download and a delete. Step is empty for
	// every other call, such as a chat prompt. Error does not print it.
	//
	// A later minor version may add values, so a switch needs a default case.
	// The set of steps one call can return is not fixed: a provider can gain
	// or lose a request.
	Step CallStep
}

func (e *APIError) Error() string {
	text := fmt.Sprintf("%s: %s (%d)", e.Provider, e.Message, e.StatusCode)
	if e.Hint != "" {
		text += "; " + e.Hint
	}
	return text
}

// ValidationError represents a request validation error.
type ValidationError struct {
	Field   string
	Message string
}

func (e *ValidationError) Error() string {
	return fmt.Sprintf("validation: %s - %s", e.Field, e.Message)
}

// StreamErrorKind names why a stream failed.
type StreamErrorKind string

const (
	// StreamTooLarge: a stream limit was passed: more than 16 MiB arrived
	// without completing an event, or a rebuilt turn grew past 16 MiB.
	StreamTooLarge StreamErrorKind = "too_large"
	// StreamIncomplete: the stream ended before the provider's end-of-stream
	// signal (for Chat Completions, data: [DONE] followed by a blank line).
	StreamIncomplete StreamErrorKind = "incomplete"
	// StreamMalformed: the stream's frames contradict each other, such as two
	// different ids for one response, or a text delta that is not a string.
	StreamMalformed StreamErrorKind = "malformed"
)

// StreamError reports a stream that failed after the provider replied with
// success: the reply broke off, broke a limit, or could not be assembled.
type StreamError struct {
	Kind    StreamErrorKind
	Message string
}

func (e *StreamError) Error() string {
	return fmt.Sprintf("stream %s: %s", e.Kind, e.Message)
}

// VideoDeleteError reports that VideoHandle.Wait has the finished video but
// could not delete the provider's stored job (HANDOFF-109). Wait returns the
// video in its VideoResponse as well; Video holds the same value so a caller
// that only inspects the error still has it.
type VideoDeleteError struct {
	// ID is the stored job's id, the VideoHandle.ID.
	ID string
	// Video is the finished video Wait received before the delete failed.
	Video VideoResponse
	// Err is the delete call's error.
	Err error
}

func (e *VideoDeleteError) Error() string {
	return fmt.Sprintf("video delete: stored job %s was not deleted: %v", e.ID, e.Err)
}

func (e *VideoDeleteError) Unwrap() error { return e.Err }

// timeNow is the clock an HTTP-date Retry-After value is read against. A test
// replaces it.
var timeNow = time.Now

// apiErrorFromReply builds the *APIError for an HTTP reply whose status is
// outside 200-299. It is the only place a reply becomes an *APIError, so every
// call type reports the same fields. The paths and the retry header come from
// the provider's config; there is no test on the provider's name.
//
// Message is the text at the provider's message path. A body that is not a
// JSON object, an empty body, and a path that is absent or holds an object, an
// array, null or empty text give "HTTP <status>". The body is never the
// message, because Error prints the message (ADR-113 ERR-007).
//
// step is the request the reply answers, for a request of a job or file call
// (ADR-113 Amendment 1); noStep for every other call.
func apiErrorFromReply(provider string, step CallStep, statusCode int, headers http.Header, body []byte) *APIError {
	apiErr := &APIError{
		Provider:   provider,
		Step:       step,
		StatusCode: statusCode,
		Message:    fmt.Sprintf("HTTP %d", statusCode),
		Body:       string(body),
		Retryable:  statusCode == 429 || statusCode >= 500,
		RetryAfter: retryAfter(headers, timeNow()),
	}

	cfg, ok := providerSpecs()[provider]
	if !ok {
		return apiErr
	}
	if cfg.RetryableHeader != "" {
		switch headers.Get(cfg.RetryableHeader) {
		case "true":
			apiErr.Retryable = true
		case "false":
			apiErr.Retryable = false
		}
	}

	var raw map[string]any
	if json.Unmarshal(body, &raw) != nil {
		return apiErr
	}
	if message := replyText(raw, cfg.ErrorMessagePath); message != "" {
		apiErr.Message = message
	}
	apiErr.Type = replyText(raw, cfg.ErrorTypePath)
	apiErr.Reason = replyText(raw, cfg.ErrorReasonPath)
	return apiErr
}

// replyText returns the text at path of an error reply: a string as it is, a
// number or a boolean in its printed form. An empty path, an absent value,
// null, an object and an array give "", as in the TypeScript and Rust SDKs.
func replyText(raw map[string]any, path string) string {
	if path == "" {
		return ""
	}
	switch value := walkPath(raw, path).(type) {
	case string:
		return value
	case float64, bool:
		return fmt.Sprintf("%v", value)
	}
	return ""
}

// retryAfter reads the wait a reply named: retry-after-ms in milliseconds,
// then retry-after in seconds (a fraction is allowed) or as an HTTP date read
// against now. It returns nil when neither header holds a readable wait or the
// wait is negative. A wait of zero is a value: the provider said to retry now.
func retryAfter(headers http.Header, now time.Time) *time.Duration {
	if wait := decimalWait(headers.Get("Retry-After-Ms"), time.Millisecond); wait != nil {
		return wait
	}
	value := strings.TrimSpace(headers.Get("Retry-After"))
	if wait := decimalWait(value, time.Second); wait != nil {
		return wait
	}
	// Only the standard HTTP date form is read (IMF-fixdate), as in the
	// TypeScript and Rust SDKs; http.ParseTime would also take two older forms.
	date, err := time.Parse(http.TimeFormat, value)
	if err != nil {
		return nil
	}
	wait := date.Sub(now).Round(time.Millisecond)
	if wait < 0 {
		return nil
	}
	return &wait
}

// decimalWait reads value as a count of unit, rounded to a whole millisecond.
// The form is digits, then optionally a point and more digits: "3", "1.5",
// "0". A sign, an exponent, a number that starts or ends with the point, or
// any other text gives nil, as does a count too large for a time.Duration.
// The three full-tier SDKs read the same form (ADR-113 ERR-003).
func decimalWait(value string, unit time.Duration) *time.Duration {
	value = strings.TrimSpace(value)
	whole, fraction, hasPoint := strings.Cut(value, ".")
	if whole == "" || strings.Trim(whole, "0123456789") != "" {
		return nil
	}
	if hasPoint && (fraction == "" || strings.Trim(fraction, "0123456789") != "") {
		return nil
	}
	count, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return nil
	}
	millis := math.Floor(count*float64(unit)/float64(time.Millisecond) + 0.5)
	if millis >= math.MaxInt64/float64(time.Millisecond) {
		return nil
	}
	wait := time.Duration(millis) * time.Millisecond
	return &wait
}
