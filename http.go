package llmkit

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"path/filepath"
	"slices"
	"strings"
	"time"

	internalproviders "github.com/aktagon/llmkit-go/v4/internal/providers"
)

// redactURLError strips the URL from a *url.Error, keeping only the
// underlying cause, so a key in a caller-supplied base URL cannot leak into logs
// via a transport failure (DNS, connection refused, TLS, timeout). No
// provider sends its key as a query parameter.
// Non-url.Error values pass through unchanged.
func redactURLError(err error) error {
	var ue *url.Error
	if errors.As(err, &ue) {
		return fmt.Errorf("%s: %w", ue.Op, ue.Err) // drops ue.URL
	}
	return err
}

// sameOrigin reports whether targetURL has the same origin as calledURL: the
// same scheme, host and port. Host case is ignored, and a missing port is the
// scheme's default (80 for http, 443 for https). It is false when either URL
// is not an absolute http or https URL.
//
// It is the one rule for a URL that a provider's reply names: the SDK sends
// the provider's auth headers to such a URL only when it has the origin of
// the URL the SDK just called. Any other URL is fetched with no auth header,
// so a reply cannot direct the API key to another host (BUG-128).
func sameOrigin(calledURL, targetURL string) bool {
	origin := func(raw string) (string, bool) {
		u, err := url.Parse(raw)
		if err != nil || u.Hostname() == "" {
			return "", false
		}
		port := u.Port()
		switch u.Scheme {
		case "http":
			if port == "" {
				port = "80"
			}
		case "https":
			if port == "" {
				port = "443"
			}
		default:
			return "", false
		}
		return u.Scheme + "://" + strings.ToLower(u.Hostname()) + ":" + port, true
	}
	called, ok := origin(calledURL)
	if !ok {
		return false
	}
	target, ok := origin(targetURL)
	return ok && called == target
}

// doPost sends a POST request and returns the response body.
// On 4xx/5xx, returns the body and an error so the caller can parse provider-specific errors.
func doPost(ctx context.Context, client *http.Client, url string, body []byte, headers map[string]string) ([]byte, error) {
	data, statusCode, retryAfter, err := doPostRaw(ctx, client, url, body, headers)
	if err != nil {
		return nil, err
	}
	if statusCode >= 400 {
		return data, errorReply(statusCode, data, retryAfter)
	}
	return data, nil
}

// errorReply is the interim *APIError every send function returns for a reply
// with an error status: the status, the body as the message, the retryable
// rule and the wait the reply's Retry-After header named. A caller that knows
// the provider re-parses the body with parseError and passes the wait on.
func errorReply(statusCode int, data []byte, retryAfter time.Duration) *APIError {
	return &APIError{
		StatusCode: statusCode,
		Message:    string(data),
		Retryable:  statusCode == 429 || statusCode >= 500,
		RetryAfter: retryAfter,
	}
}

// doGetRaw sends a GET request and returns body + status code without
// wrapping non-2xx as APIError. Catalogue paths (ADR-019) use this so
// the runtime can read provider error envelopes for scope-vs-unavailable
// classification before deciding which sentinel to surface.
func doGetRaw(ctx context.Context, client *http.Client, url string, headers map[string]string) ([]byte, int, error) {
	// The catalogue reports sentinel errors, not an *APIError, so the
	// Retry-After wait has no field to land in.
	data, statusCode, _, err := doBodylessRaw(ctx, client, "GET", url, headers)
	return data, statusCode, err
}

// doDelete sends a DELETE request and returns the response body. A 4xx/5xx
// returns the body and an APIError, like doGet.
func doDelete(ctx context.Context, client *http.Client, url string, headers map[string]string) ([]byte, error) {
	data, statusCode, retryAfter, err := doBodylessRaw(ctx, client, "DELETE", url, headers)
	if err != nil {
		return nil, err
	}
	if statusCode >= 400 {
		return data, errorReply(statusCode, data, retryAfter)
	}
	return data, nil
}

// doBodylessRaw sends a request without a body (GET, DELETE) and returns the
// body, the status code and the reply's Retry-After wait. Transport errors are
// redacted (VULN-001).
func doBodylessRaw(ctx context.Context, client *http.Client, method, url string, headers map[string]string) ([]byte, int, time.Duration, error) {
	req, err := http.NewRequestWithContext(ctx, method, url, nil)
	if err != nil {
		return nil, 0, 0, redactURLError(err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, 0, redactURLError(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, resp.StatusCode, 0, err
	}
	return data, resp.StatusCode, extractRetryAfter(resp.Header), nil
}

// doPostRaw sends a POST request and returns the body, the status code and the
// reply's Retry-After wait, without error handling.
func doPostRaw(ctx context.Context, client *http.Client, url string, body []byte, headers map[string]string) ([]byte, int, time.Duration, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return nil, 0, 0, redactURLError(err)
	}

	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, 0, redactURLError(err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, resp.StatusCode, 0, err
	}

	return data, resp.StatusCode, extractRetryAfter(resp.Header), nil
}

// quoteEscaper mirrors mime/multipart's escapeQuotes and additionally strips
// CR/LF: a quote or newline in a caller-controlled field name or filename must
// not break out of the Content-Disposition part header (HANDOFF-036 A2).
var quoteEscaper = strings.NewReplacer("\\", "\\\\", `"`, "\\\"", "\r", "", "\n", "")

func escapeQuotes(s string) string {
	return quoteEscaper.Replace(s)
}

// doMultipartPost sends a multipart POST request for file uploads and returns
// the body, the status code and the reply's Retry-After wait.
// If mimeType is empty, Content-Type is derived from the filename
// extension via detectMimeType.
func doMultipartPost(ctx context.Context, client *http.Client, url string,
	fieldName, filename, mimeType string, data []byte, fields map[string]string, headers map[string]string) ([]byte, int, time.Duration, error) {

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)

	// Add extra fields
	for k, v := range fields {
		if err := w.WriteField(k, v); err != nil {
			return nil, 0, 0, err
		}
	}

	if mimeType == "" {
		mimeType = detectMimeType(filename)
	}
	h := make(textproto.MIMEHeader)
	h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, escapeQuotes(fieldName), escapeQuotes(filename)))
	h.Set("Content-Type", mimeType)
	fw, err := w.CreatePart(h)
	if err != nil {
		return nil, 0, 0, err
	}
	if _, err := fw.Write(data); err != nil {
		return nil, 0, 0, err
	}

	if err := w.Close(); err != nil {
		return nil, 0, 0, err
	}

	req, err := http.NewRequestWithContext(ctx, "POST", url, &buf)
	if err != nil {
		return nil, 0, 0, redactURLError(err)
	}

	req.Header.Set("Content-Type", w.FormDataContentType())
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, 0, redactURLError(err)
	}
	defer resp.Body.Close()

	respData, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, resp.StatusCode, 0, err
	}

	return respData, resp.StatusCode, extractRetryAfter(resp.Header), nil
}

// multipartFile is one file part inside a multipart/form-data request.
// fieldName is the form field name (use a trailing "[]" when the API
// expects an array of files, e.g. OpenAI's "image[]").
type multipartFile struct {
	fieldName string
	filename  string
	mimeType  string
	bytes     []byte
}

// multipartField is one plain string field inside a multipart/form-data
// request. A slice of them keeps the field order fixed on the wire.
type multipartField struct {
	name  string
	value string
}

// doMultipartPostMulti sends a multipart POST with one or more file parts
// and zero-or-more plain string fields. Mirrors doMultipartPost's wire
// shape — fields written first in the given order, then files in the given
// order. On non-2xx the body is returned alongside an *APIError so callers
// can hand it to parseError.
func doMultipartPostMulti(ctx context.Context, client *http.Client, url string,
	files []multipartFile, fields []multipartField, headers map[string]string) ([]byte, error) {

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)

	for _, f := range fields {
		if err := w.WriteField(f.name, f.value); err != nil {
			return nil, err
		}
	}

	for _, f := range files {
		mime := f.mimeType
		if mime == "" {
			mime = detectMimeType(f.filename)
		}
		h := make(textproto.MIMEHeader)
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, escapeQuotes(f.fieldName), escapeQuotes(f.filename)))
		h.Set("Content-Type", mime)
		fw, err := w.CreatePart(h)
		if err != nil {
			return nil, err
		}
		if _, err := fw.Write(f.bytes); err != nil {
			return nil, err
		}
	}

	if err := w.Close(); err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, "POST", url, &buf)
	if err != nil {
		return nil, redactURLError(err)
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, redactURLError(err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return data, errorReply(resp.StatusCode, data, extractRetryAfter(resp.Header))
	}
	return data, nil
}

// doSigV4Post sends a POST request signed with AWS SigV4. customHeaders are
// caller-supplied custom headers (Client.AddHeader, ADR-052); they are added
// AFTER signing so they ride alongside the request without altering the AWS
// signature (extra unsigned headers are permitted, and a gateway in front of
// Bedrock can read them).
func doSigV4Post(ctx context.Context, client *http.Client, url string, body []byte,
	accessKey, secretKey, sessionToken, region, service string, customHeaders map[string]string) ([]byte, error) {

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return nil, redactURLError(err)
	}
	req.Header.Set("Content-Type", "application/json")

	signSigV4(req, body, accessKey, secretKey, sessionToken, region, service)
	for k, v := range customHeaders {
		if req.Header.Get(k) == "" { // never overwrite a signed header (auth/amz/content-type)
			req.Header.Set(k, v)
		}
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, redactURLError(err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		return data, errorReply(resp.StatusCode, data, extractRetryAfter(resp.Header))
	}
	return data, nil
}

// doSigV4Get sends a GET request signed with AWS SigV4. The body is empty, so
// the payload hash is the SHA-256 of the empty string. Used by the Bedrock
// video poll (GetAsyncInvoke), whose ARN is percent-encoded into the URL path
// by the caller — signSigV4 signs the escaped path so the signature matches
// the bytes on the wire.
func doSigV4Get(ctx context.Context, client *http.Client, url string,
	accessKey, secretKey, sessionToken, region, service string, customHeaders map[string]string) ([]byte, error) {

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, redactURLError(err)
	}

	signSigV4(req, nil, accessKey, secretKey, sessionToken, region, service)
	for k, v := range customHeaders {
		if req.Header.Get(k) == "" { // never overwrite a signed header (auth/amz/content-type)
			req.Header.Set(k, v)
		}
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, redactURLError(err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		return data, errorReply(resp.StatusCode, data, extractRetryAfter(resp.Header))
	}
	return data, nil
}

// streamLocators are the ADR-013 locators a stream reads its finish reason,
// response id and model from (ADR-099 CRF-014). Each takes the form
// `event_name:json.path` (event-typed SSE — Anthropic message_delta) or bare
// `json.path` (data-only SSE — OpenAI / Grok / Google). Empty disables capture.
type streamLocators struct {
	FinishReason string
	ID           string
	Model        string
}

// streamFields are the values the locators found. Each is nil when no frame
// matched its locator.
type streamFields struct {
	FinishReason *string
	ID           *string
	Model        *string
	// Body is the response a final event carried (StreamDef.FinalBodyPath),
	// nil when the stream declares no final events. The finish reason is
	// decoded with it, as a one-shot body is (ADR-099 CRF-007).
	Body map[string]any
}

// streamErrorEvent returns the *APIError an error event reports, or nil when
// the frame is not one of the stream's error events. The status is 200: the
// HTTP reply succeeded and the failure arrived in it. Retryable is set only for
// a code the stream lists; every other code, an unknown one included, is not.
func streamErrorEvent(provider string, streamCfg *internalproviders.StreamDef, parsed map[string]any, currentEvent, data string) *APIError {
	for _, ev := range streamCfg.ErrorEvents {
		if ev.Event != currentEvent {
			continue
		}
		code := ""
		if pathPresent(parsed, ev.CodePath) {
			code = extractPath(parsed, ev.CodePath)
		}
		message := ""
		if pathPresent(parsed, ev.MessagePath) {
			message = extractPath(parsed, ev.MessagePath)
		}
		// An error event with no name matches a data frame only when its
		// message path holds a value: OpenRouter reports a mid-stream failure
		// as an ordinary frame with a top-level error (ADR-111 TRB-007).
		if ev.Event == "" && (message == "" || message == "<nil>") {
			continue
		}
		if message == "" {
			message = data
		}
		return &APIError{
			Provider:   provider,
			StatusCode: http.StatusOK,
			Type:       code,
			Message:    message,
			Retryable:  code != "" && slices.Contains(streamCfg.RetryableErrorCodes, code),
		}
	}
	return nil
}

// readFinalBody reads usage and the bare stream locators in the response a
// final event carries, and keeps the body for finish-reason decoding.
func readFinalBody(final map[string]any, streamCfg *internalproviders.StreamDef, locs streamLocators, usage *Usage, fields *streamFields) {
	if final == nil {
		return
	}
	fields.Body = final
	if v := optIntPath(final, streamCfg.UsageInputPath); v != nil {
		usage.Input = v
	}
	if v := optIntPath(final, streamCfg.UsageOutputPath); v != nil {
		usage.Output = v
	}
	if v := optStringPath(final, locs.FinishReason); v != nil && *v != "" {
		fields.FinishReason = v
	}
	if v := optStringPath(final, locs.ID); v != nil && *v != "" {
		fields.ID = v
	}
	if v := optStringPath(final, locs.Model); v != nil && *v != "" {
		fields.Model = v
	}
}

// streamLocator is one ADR-013 locator split into its optional event name and
// its JSON path.
type streamLocator struct {
	event string
	path  string
}

// read returns the string at the locator's path in a frame of the locator's
// event, or "" when the frame does not match or carries no value there.
func (l streamLocator) read(parsed map[string]any, currentEvent string) string {
	if l.path == "" || (l.event != "" && l.event != currentEvent) || !pathPresent(parsed, l.path) {
		return ""
	}
	// pathPresent already vetoes nil; the "<nil>" check guards against
	// extractPath's fmt.Sprint path that stringifies a present-but-nil value
	// (OpenAI mid-stream `finish_reason: null`). The TS and Rust parsers
	// return "" for null and rely on truthiness — Go alone needs the literal.
	if v := extractPath(parsed, l.path); v != "<nil>" {
		return v
	}
	return ""
}

// parseStreamFinishPath splits an ADR-013 stream locator into its optional
// event-name prefix and the JSON path. `event_name:json.path` returns
// (event_name, json.path); bare `json.path` returns ("", json.path); empty
// returns ("", "").
func parseStreamFinishPath(p string) streamLocator {
	if p == "" {
		return streamLocator{}
	}
	if idx := strings.Index(p, ":"); idx >= 0 {
		return streamLocator{event: p[:idx], path: p[idx+1:]}
	}
	return streamLocator{path: p}
}

// detectMimeType returns MIME type based on file extension.
func detectMimeType(path string) string {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".pdf":
		return "application/pdf"
	case ".json":
		return "application/json"
	case ".txt":
		return "text/plain"
	case ".md":
		return "text/markdown"
	case ".csv":
		return "text/csv"
	case ".png":
		return "image/png"
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".gif":
		return "image/gif"
	case ".webp":
		return "image/webp"
	default:
		return "application/octet-stream"
	}
}
