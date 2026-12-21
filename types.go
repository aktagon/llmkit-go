package llmkit

import (
	"net/http"
	"strings"
	"time"
)

// Provider identifies an LLM provider with its API key and optional overrides.
type Provider struct {
	Name    string // "anthropic", "openai", "google", "grok"
	APIKey  string
	Model   string // optional, uses default if empty
	BaseURL string // optional, overrides default API endpoint
	// Headers are custom HTTP headers added via Client.AddHeader (ADR-052).
	// Merged into every request before the provider auth header and the
	// static required header, so a gateway header (e.g. cf-aig-authorization)
	// rides alongside the provider key without clobbering it.
	Headers map[string]string
	// Timeout is how long a request waits for the next response bytes
	// (Client.Timeout, BUG-062). Zero means the 600 s default, so a
	// Provider built by hand still times out; negative disables it.
	Timeout time.Duration
	// HTTPClient sends every request made from this Provider, and every
	// poll of a job handle that stores it (Client.HTTPClient, ADR-112). nil
	// means http.DefaultClient. A per-call client option wins over it. The
	// client is used as given and never modified; Timeout still applies.
	HTTPClient *http.Client
}

// baseURLOverride is the caller's base URL with trailing slashes removed, or
// "" when the caller set none. Every request URL built from the override
// reads it here, so "https://gateway.example/" and "https://gateway.example"
// give the same request path (BUG-064). The stored BaseURL is not changed.
func (p Provider) baseURLOverride() string {
	return strings.TrimRight(p.BaseURL, "/")
}

// Tool is a callable function for the agent: its definition, which the
// request carries as a ToolDefinition, plus Run, which the Agent keeps beside
// the Request (ADR-098 RQC-018).
type Tool struct {
	Name        string
	Description string
	Schema      map[string]any
	Run         func(map[string]any) (string, error)
}

// definition is the plain-data part of t that Request.Tools carries.
func (t Tool) definition() ToolDefinition {
	return ToolDefinition{Name: t.Name, Description: t.Description, Schema: t.Schema}
}

// toolDefinitions maps tools to the definitions Request.Tools carries.
func toolDefinitions(tools []Tool) []ToolDefinition {
	if len(tools) == 0 {
		return nil
	}
	defs := make([]ToolDefinition, len(tools))
	for i, t := range tools {
		defs[i] = t.definition()
	}
	return defs
}

// Harm category constants for SafetySetting.Category.
const (
	HarmCategoryHarassment       = "HARM_CATEGORY_HARASSMENT"
	HarmCategoryHateSpeech       = "HARM_CATEGORY_HATE_SPEECH"
	HarmCategorySexuallyExplicit = "HARM_CATEGORY_SEXUALLY_EXPLICIT"
	HarmCategoryDangerousContent = "HARM_CATEGORY_DANGEROUS_CONTENT"
	HarmCategoryCivicIntegrity   = "HARM_CATEGORY_CIVIC_INTEGRITY"
)

// Harm block threshold constants for SafetySetting.Threshold.
const (
	HarmBlockThresholdNone           = "BLOCK_NONE"
	HarmBlockThresholdLowAndAbove    = "BLOCK_LOW_AND_ABOVE"
	HarmBlockThresholdMediumAndAbove = "BLOCK_MEDIUM_AND_ABOVE"
	HarmBlockThresholdHighOnly       = "BLOCK_ONLY_HIGH"
)

// Option configures the transport and poll policy of a BatchHandle Wait or
// Poll call. Request-shaping settings live on Request (ADR-098).
type Option func(*options)

type options struct {
	httpClient        *http.Client
	maxToolIterations int
	caching           bool
	cacheTTL          *time.Duration // nil: the provider default
	middleware        []MiddlewareFn
	raw               bool
	pollTimeout       time.Duration
}

func defaultOptions() *options {
	// httpClient starts nil: requestClient picks the client where the request
	// is sent, so a per-call option can be told from the default (ADR-112).
	return &options{
		maxToolIterations: 10,
	}
}

func resolveOptions(opts []Option) *options {
	o := defaultOptions()
	for _, fn := range opts {
		fn(o)
	}
	return o
}

// WithHTTPClient sets a custom HTTP client.
func WithHTTPClient(c *http.Client) Option {
	return func(o *options) { o.httpClient = c }
}

// WithPollTimeout overrides the overall wall-clock backstop for a blocking
// batch Wait (ADR-062 OQ-1). The default is ~10 minutes — a sane ceiling for a
// request/serverless thread. Raise it (up to the provider's batch window, e.g.
// OpenAI's 24h) for a caller that legitimately blocks on a long batch; the
// caller ctx deadline still bounds Wait first. This is the OVERALL loop
// deadline, not a per-request HTTP timeout (that is WithHTTPClient's transport).
func WithPollTimeout(d time.Duration) Option {
	return func(o *options) { o.pollTimeout = d }
}

// withRaw opts the call into populating Response.Raw with the parsed
// provider response body (ADR-014). Internal — typed-builder users
// reach this via *Text.Raw() / *Agent.Raw(); BatchHandle.Wait reads
// h.Raw and applies this option itself.
func withRaw() Option {
	return func(o *options) { o.raw = true }
}
