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

	internalproviders "github.com/aktagon/llmkit-go/v5/internal/providers"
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

// urlOrigin returns the origin of an absolute http or https URL as
// scheme://host:port. Host case is ignored, and a missing port is the
// scheme's default (80 for http, 443 for https). ok is false for any other
// URL.
func urlOrigin(raw string) (origin string, ok bool) {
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

// sameOrigin reports whether targetURL has the same origin as calledURL: the
// same scheme, host and port (urlOrigin). It is false when either URL is not
// an absolute http or https URL.
//
// It is the one origin rule of the SDK, used in two places. A URL that a
// provider's reply names gets the provider's auth headers only when it has
// the origin of the URL the SDK just called (BUG-128). The default HTTP
// client follows a redirect only to the origin of the request that was
// redirected (refuseOtherOrigin). The video download keeps its headers only
// while every hop is on the origin of the first (dropHeadersOffOrigin).
func sameOrigin(calledURL, targetURL string) bool {
	called, ok := urlOrigin(calledURL)
	if !ok {
		return false
	}
	target, ok := urlOrigin(targetURL)
	return ok && called == target
}

// refuseOtherOrigin is the CheckRedirect of the HTTP client llmkit uses when
// the caller supplied none (ADR-112 Amendment 1). It follows a redirect only
// when the target has the origin of the previous hop, so every hop stays on
// the origin of the request before it. net/http drops Authorization and
// cookies when a redirect changes the host and keeps every other header, so
// a custom key header such as x-api-key would reach the other host.
//
// The error names the redirect status and the target's scheme and host. It
// never holds the target's path or query, or a request header. It keeps the
// limit of 10 redirects that net/http applies when CheckRedirect is nil.
func refuseOtherOrigin(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	if len(via) == 0 || sameOrigin(via[len(via)-1].URL.String(), req.URL.String()) {
		return nil
	}
	status := 0
	if req.Response != nil {
		status = req.Response.StatusCode
	}
	return fmt.Errorf("redirect refused: status %d names another origin (%s://%s); llmkit's default HTTP client follows a redirect only on the origin it called", status, req.URL.Scheme, req.URL.Host)
}

// dropHeadersOffOrigin is the CheckRedirect of the default client for the
// video download step, and for that step only (ADR-112 Amendment 1,
// HTTP-012). A provider may redirect a download to a storage host on
// purpose, so the redirect is followed. Once a hop has left the origin of
// the first request, that hop and every later one go out with no request
// header: no key, no caller header and no Referer. A redirect that stays on
// the first origin keeps the headers.
//
// net/http copies the first request's headers onto each redirected request
// and then calls CheckRedirect, so the headers are removed here on every hop
// after the chain left the first origin, also on a hop that returns to it.
func dropHeadersOffOrigin(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	first := via[0].URL.String()
	for _, hop := range append(via[1:len(via):len(via)], req) {
		if !sameOrigin(first, hop.URL.String()) {
			req.Header = http.Header{}
			break
		}
	}
	return nil
}

// doPost sends a POST request and returns the response body. A reply outside 200-299
// returns the body and the provider's *APIError.
func doPost(ctx context.Context, client *http.Client, provider string, step CallStep, url string, body []byte, headers map[string]string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return nil, redactURLError(err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	return sendForBody(client, provider, step, req)
}

// noStep is the step of a call that is no request of a job or file call, such
// as a chat prompt: its API error names no step.
const noStep CallStep = ""

// sendForBody sends req and returns the reply body. A reply outside 200-299 returns
// the body and the *APIError apiErrorFromReply builds from it, with step as
// its Step. Every send function ends here, so no error reply misses a field.
// Transport errors are redacted (VULN-001).
func sendForBody(client *http.Client, provider string, step CallStep, req *http.Request) ([]byte, error) {
	data, statusCode, replyHeaders, err := sendRaw(client, req)
	if err != nil {
		return nil, err
	}
	if statusCode < 200 || statusCode > 299 {
		return data, apiErrorFromReply(provider, step, statusCode, replyHeaders, data)
	}
	return data, nil
}

// sendRaw sends req and returns the reply body, status and headers without
// turning an error status into an error.
func sendRaw(client *http.Client, req *http.Request) ([]byte, int, http.Header, error) {
	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, nil, redactURLError(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, resp.StatusCode, nil, err
	}
	return data, resp.StatusCode, resp.Header, nil
}

// doGetRaw sends a GET request and returns the body, status and reply headers
// without turning an error status into an error. The catalogue paths (ADR-019)
// use this: they read the reply to choose a sentinel error, then attach the
// *APIError to it.
func doGetRaw(ctx context.Context, client *http.Client, url string, headers map[string]string) ([]byte, int, http.Header, error) {
	req, err := bodylessRequest(ctx, "GET", url, headers)
	if err != nil {
		return nil, 0, nil, err
	}
	return sendRaw(client, req)
}

// doGet sends a GET request and returns the response body. A reply outside 200-299
// returns the body and the provider's *APIError.
func doGet(ctx context.Context, client *http.Client, provider string, step CallStep, url string, headers map[string]string) ([]byte, error) {
	req, err := bodylessRequest(ctx, "GET", url, headers)
	if err != nil {
		return nil, err
	}
	return sendForBody(client, provider, step, req)
}

// doDelete sends a DELETE request and returns the response body. A reply outside 200-299
// reply returns the body and the provider's *APIError.
func doDelete(ctx context.Context, client *http.Client, provider string, step CallStep, url string, headers map[string]string) ([]byte, error) {
	req, err := bodylessRequest(ctx, "DELETE", url, headers)
	if err != nil {
		return nil, err
	}
	return sendForBody(client, provider, step, req)
}

// bodylessRequest builds a request without a body (GET, DELETE).
func bodylessRequest(ctx context.Context, method, url string, headers map[string]string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, url, nil)
	if err != nil {
		return nil, redactURLError(err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	return req, nil
}

// quoteEscaper mirrors mime/multipart's escapeQuotes and additionally strips
// CR/LF: a quote or newline in a caller-controlled field name or filename must
// not break out of the Content-Disposition part header (HANDOFF-036 A2).
var quoteEscaper = strings.NewReplacer("\\", "\\\\", `"`, "\\\"", "\r", "", "\n", "")

func escapeQuotes(s string) string {
	return quoteEscaper.Replace(s)
}

// doMultipartPost sends a multipart POST request for file uploads and returns
// the response body. A reply outside 200-299 returns the body and the provider's
// *APIError. If mimeType is empty, Content-Type is derived from the filename
// extension via detectMimeType.
func doMultipartPost(ctx context.Context, client *http.Client, provider string, step CallStep, url string,
	fieldName, filename, mimeType string, data []byte, fields map[string]string, headers map[string]string) ([]byte, error) {

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)

	// Add extra fields
	for k, v := range fields {
		if err := w.WriteField(k, v); err != nil {
			return nil, err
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
		return nil, err
	}
	if _, err := fw.Write(data); err != nil {
		return nil, err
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

	return sendForBody(client, provider, step, req)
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
// order. A reply outside 200-299 returns the body and the provider's *APIError.
func doMultipartPostMulti(ctx context.Context, client *http.Client, provider, url string,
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

	return sendForBody(client, provider, noStep, req)
}

// doSigV4Post sends a POST request signed with AWS SigV4. customHeaders are
// caller-supplied custom headers (Client.AddHeader, ADR-052); they are added
// AFTER signing so they ride alongside the request without altering the AWS
// signature (extra unsigned headers are permitted, and a gateway in front of
// Bedrock can read them).
func doSigV4Post(ctx context.Context, client *http.Client, provider string, step CallStep, url string, body []byte,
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

	return sendForBody(client, provider, step, req)
}

// doSigV4Get sends a GET request signed with AWS SigV4. The body is empty, so
// the payload hash is the SHA-256 of the empty string. Used by the Bedrock
// video poll (GetAsyncInvoke), whose ARN is percent-encoded into the URL path
// by the caller — signSigV4 signs the escaped path so the signature matches
// the bytes on the wire.
func doSigV4Get(ctx context.Context, client *http.Client, provider string, step CallStep, url string,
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

	return sendForBody(client, provider, step, req)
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
