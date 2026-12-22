package llmkit

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"net/http"
	"strconv"
	"strings"
	"time"

	internalproviders "github.com/aktagon/llmkit-go/v5/internal/providers"
)

// Telemetry is the opt-in observability config (ADR-059, superseding ADR-054's
// transport half). Attach it with Client.AddTelemetry: on every provider call —
// success and rejection — llmkit builds an OTEL GenAI-aligned OTLP span (proto3
// JSON) and hands the finished bytes to Export. llmkit performs no telemetry
// network I/O and spawns no goroutine; what Export does with the bytes (enqueue
// into an OTEL SDK, POST, drop) and all batching/backpressure/shutdown is the
// caller's concern. Off unless attached; a nil Export is a ValidationError (the
// honest-contract lineage — no enabled-but-no-sink state). Use HTTPExport for a
// batteries POST. A sibling of the ADR-052 baseURL / custom-header runtime
//
type Telemetry struct {
	// Export receives the finished OTLP/HTTP proto3-JSON bytes for one span,
	// called synchronously on the post phase. Mandatory. Use HTTPExport for the
	// batteries POST, or supply your own to bridge into an existing OTEL stack.
	Export func([]byte)
	// CaptureContent gates tier-2 message payloads (default false for privacy).
	// The middleware Event does not carry payloads yet, so this reserves the
	// semantics; content-log emission is a deferred follow-up (ADR-054 tier 2).
	CaptureContent bool
}

// AddTelemetry enables opt-in telemetry on this client. The builder rides the
// middleware seam, so every capability path that fires middleware emits one OTEL
// span on the post phase. A nil Export is fail-loud: the first call is vetoed
// with a ValidationError naming the field (Go defers construction-time
// validation to first use, the resolveModel idiom). Returns the same *Client
// for chaining.
func (c *Client) AddTelemetry(t Telemetry) *Client {
	mw := makeTelemetryMiddleware(t)
	// Inject into every builder prototype that carries a middleware seam.
	// Chain clones copy the prototype's slice, so this reaches every call.
	// Speech/Transcription have no middleware runtime yet (ADR-049/051) and
	// are covered when that seam lands.
	c.Text.middleware = append(c.Text.middleware, mw)
	c.Image.middleware = append(c.Image.middleware, mw)
	c.Music.middleware = append(c.Music.middleware, mw)
	c.Video.middleware = append(c.Video.middleware, mw)
	c.Agent.middleware = append(c.Agent.middleware, mw)
	c.Upload.middleware = append(c.Upload.middleware, mw)
	// Client-scoped seam: the models/catalogue runtime has no per-builder
	// middleware chain, so it fires the client list (HANDOFF-036 A3).
	c.middleware = append(c.middleware, mw)
	return c
}

// makeTelemetryMiddleware builds the export hook. Nil Export -> pre-phase veto
// (fail-loud, TEL-017). Otherwise the post phase builds the OTLP payload and
// calls Export SYNCHRONOUSLY — no goroutine, no thread (TEL-013/016). A panicking
// callback is recovered so telemetry never surfaces to the caller (fail-open).
func makeTelemetryMiddleware(t Telemetry) MiddlewareFn {
	return func(ctx context.Context, e Event) error {
		if t.Export == nil {
			if e.Phase == PhasePre {
				return &ValidationError{
					Field:   "telemetry.export",
					Message: "export is required when telemetry is enabled (use HTTPExport for a batteries POST)",
				}
			}
			return nil
		}
		if e.Phase != PhasePost {
			return nil
		}
		defer func() { _ = recover() }()
		t.Export(buildTelemetryPayload(e))
		return nil
	}
}

// buildTelemetryPayloadAt is the PURE event-level payload builder: span
// identity + timing are injected so the parity goldens can drive a real
// post-phase Event with fixed values. It reads e.ErrType verbatim — the kind
// was stamped at the firePost seam, where the typed error still exists
// (ADR-071); no classification happens here.
func buildTelemetryPayloadAt(e Event, traceID, spanID, startNano, endNano string) []byte {
	op, ok := internalproviders.TelemetryOperationName[e.Op]
	if !ok {
		op = string(e.Op)
	}
	return buildOTLPTraces(
		op, e.Provider, e.Model, e.Usage.Input, e.Usage.Output, e.ErrType,
		traceID, spanID, startNano, endNano,
	)
}

// buildTelemetryPayload is the production wrapper: fresh span identity + the
// wall clock around the pure builder.
func buildTelemetryPayload(e Event) []byte {
	now := strconv.FormatInt(time.Now().UnixNano(), 10)
	return buildTelemetryPayloadAt(e, randHex(16), randHex(8), now, now)
}

var telemetryHTTPClient = &http.Client{Timeout: 5 * time.Second}

// HTTPExport returns an Export callback that POSTs each OTLP payload to
// endpoint + "/v1/traces" with a bounded timeout, fail-open (every network
// error is swallowed). It spawns no background worker and needs no Close.
//
// Low-volume only: the POST is SYNCHRONOUS on the request path, so a slow or
// hung collector adds up to the client timeout of latency to the call. For high
// volume, hand your own Export callback that enqueues into your OTEL SDK's batch
// processor instead.
func HTTPExport(endpoint string, headers map[string]string) func([]byte) {
	url := strings.TrimRight(endpoint, "/") + internalproviders.TelemetryTracesPath
	return func(payload []byte) {
		h := map[string]string{"content-type": "application/json"}
		for k, v := range headers {
			h[k] = v
		}
		// The collector is not a provider, so the reply builds no *APIError.
		req, err := http.NewRequestWithContext(context.Background(), "POST", url, bytes.NewReader(payload))
		if err != nil {
			return
		}
		for k, v := range h {
			req.Header.Set(k, v)
		}
		_, _, _, _ = sendRaw(telemetryHTTPClient, req)
	}
}

func randHex(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// --- OTLP/HTTP JSON encoding (ExportTraceServiceRequest, proto3-JSON) ---
// int64 fields (times, token counts) render as strings; traceId/spanId as hex;
// this matches the OTLP/JSON spec and is asserted byte/value-identical across
//

type otlpAnyValue struct {
	StringValue *string `json:"stringValue,omitempty"`
	IntValue    *string `json:"intValue,omitempty"`
}

type otlpKeyValue struct {
	Key   string       `json:"key"`
	Value otlpAnyValue `json:"value"`
}

type otlpStatus struct {
	Code int `json:"code"`
}

type otlpSpan struct {
	TraceID           string         `json:"traceId"`
	SpanID            string         `json:"spanId"`
	Name              string         `json:"name"`
	Kind              int            `json:"kind"`
	StartTimeUnixNano string         `json:"startTimeUnixNano"`
	EndTimeUnixNano   string         `json:"endTimeUnixNano"`
	Attributes        []otlpKeyValue `json:"attributes"`
	Status            *otlpStatus    `json:"status,omitempty"`
}

type otlpScope struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

type otlpScopeSpans struct {
	Scope otlpScope  `json:"scope"`
	Spans []otlpSpan `json:"spans"`
}

type otlpResource struct {
	Attributes []otlpKeyValue `json:"attributes"`
}

type otlpResourceSpans struct {
	Resource   otlpResource     `json:"resource"`
	ScopeSpans []otlpScopeSpans `json:"scopeSpans"`
}

type otlpTraces struct {
	ResourceSpans []otlpResourceSpans `json:"resourceSpans"`
}

func stringAttr(key, val string) otlpKeyValue {
	v := val
	return otlpKeyValue{Key: key, Value: otlpAnyValue{StringValue: &v}}
}

func intAttr(key string, val int) otlpKeyValue {
	s := strconv.Itoa(val)
	return otlpKeyValue{Key: key, Value: otlpAnyValue{IntValue: &s}}
}

// buildOTLPTraces is the PURE, deterministic OTLP-payload builder. Given the
// call's primitives plus injectable span identity + timing, it returns the
// exact JSON the exporter POSTs — the parity fixture calls it with fixed inputs
// so all four SDKs are asserted value-identical.
// The emission test is REPORTED-NESS, not magnitude (ADR-081 AVAIL-006). OTEL
// asks that UNSET attributes be omitted, not zero-valued ones, and the old
// `> 0` guard read the wrong signal in both directions: it suppressed a
// genuinely observed zero and would have emitted an invented one.
func buildOTLPTraces(operationName, provider, model string, inputTokens, outputTokens *int, errorType, traceID, spanID, startNano, endNano string) []byte {
	attrs := []otlpKeyValue{
		stringAttr(internalproviders.OtelAttrOp, operationName),
		stringAttr(internalproviders.OtelAttrProvider, provider),
		stringAttr(internalproviders.OtelAttrModel, model),
	}
	if inputTokens != nil {
		attrs = append(attrs, intAttr(internalproviders.OtelUsageInput, *inputTokens))
	}
	if outputTokens != nil {
		attrs = append(attrs, intAttr(internalproviders.OtelUsageOutput, *outputTokens))
	}
	var status *otlpStatus
	if errorType != "" {
		attrs = append(attrs, stringAttr(internalproviders.OtelAttrErrType, errorType))
		status = &otlpStatus{Code: 2}
	}
	payload := otlpTraces{ResourceSpans: []otlpResourceSpans{{
		Resource: otlpResource{Attributes: []otlpKeyValue{stringAttr("service.name", "llmkit")}},
		ScopeSpans: []otlpScopeSpans{{
			Scope: otlpScope{Name: "llmkit", Version: internalproviders.TelemetrySemconvVersion},
			Spans: []otlpSpan{{
				TraceID:           traceID,
				SpanID:            spanID,
				Name:              operationName + " " + model,
				Kind:              3,
				StartTimeUnixNano: startNano,
				EndTimeUnixNano:   endNano,
				Attributes:        attrs,
				Status:            status,
			}},
		}},
	}}}
	b, _ := marshalWire(payload)
	return b
}
