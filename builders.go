// Code generated — DO NOT EDIT.

// Typed-builder API (ADR-009 / plan 016 / plan 018). Hoisted into
// package llmkit at the root once the legacy free-function layer
// was deleted (ADR-010).
package llmkit

import (
	"net/http"
	"time"

	"github.com/aktagon/llmkit-go/v4/providers"
)

// providerConfig holds per-provider auth + endpoint details.
// baseURL is an internal override mainly used by tests pointing
// at httptest.Server URLs; per-provider constructors leave it
// empty so the canonical endpoint from the provider catalog wins.
type providerConfig struct {
	name    string
	apiKey  string
	baseURL string
	// headers are custom HTTP headers added via Client.AddHeader
	// (ADR-052); copied onto every request's Provider.
	headers map[string]string
	// timeout is the wait for the next response bytes, set via
	// Client.Timeout (BUG-062); copied onto every request's Provider.
	timeout time.Duration
	// httpClient sends every request, set via Client.HTTPClient
	// (ADR-112); nil means the default client. Copied onto every
	// request's Provider.
	httpClient *http.Client
}

// defaultTimeout is the defaultSeconds fact of Timeout.
const defaultTimeout = 600 * time.Second

// toProvider lowers the internal config to a Provider for the
// internal request runtime.
func (pc providerConfig) toProvider(model string) Provider {
	return Provider{Name: pc.name, APIKey: pc.apiKey, Model: model, BaseURL: pc.baseURL, Headers: pc.headers, Timeout: pc.timeout, HTTPClient: pc.httpClient}
}

// Client is the entry point for the typed-builder API. Each
// sub-namespace field is a *<Capability> builder prototype tied to
// this client; chain methods return new instances, the field stays
// constant.
type Client struct {
	provider providerConfig
	// middleware is the client-scoped hook list (ADR-054): AddTelemetry
	// appends here so paths without a per-builder middleware seam (the
	// models/catalogue runtime, HANDOFF-036 A3) still fire client hooks.
	middleware []MiddlewareFn
	// modelCache holds each provider's live model list for one hour
	// (ADR-102 MPT-005). Sends never read it.
	modelCache    *modelCache
	Text          *Text
	Image         *Image
	Music         *Music
	Speech        *Speech
	Transcription *Transcription
	Video         *Video
	Agent         *Agent
	Upload        *Upload
	Models        *Models
	Providers     *Providers
}

func newClient(p providers.ProviderName, apiKey string) *Client {
	c := &Client{provider: providerConfig{name: string(p), apiKey: apiKey, timeout: defaultTimeout}, modelCache: newModelCache()}
	c.Text = &Text{client: c}
	c.Image = &Image{client: c}
	c.Music = &Music{client: c}
	c.Speech = &Speech{client: c}
	c.Transcription = &Transcription{client: c}
	c.Video = &Video{client: c}
	c.Agent = &Agent{client: c}
	c.Upload = &Upload{client: c}
	c.Models = &Models{client: c}
	c.Providers = &Providers{client: c}
	return c
}

// New constructs a Client for the given provider (ADR-040: the typed
// providers.ProviderName identity). Per-provider helpers below are
// ergonomic shortcuts; a slug from config crosses in via providers.Parse.
func New(p providers.ProviderName, apiKey string) *Client { return newClient(p, apiKey) }

// === Per-provider constructors ===
func Ai21(apiKey string) *Client       { return newClient(providers.AI21, apiKey) }
func Anthropic(apiKey string) *Client  { return newClient(providers.Anthropic, apiKey) }
func Assemblyai(apiKey string) *Client { return newClient(providers.Assemblyai, apiKey) }
func Azure(apiKey string) *Client      { return newClient(providers.Azure, apiKey) }
func Bedrock(apiKey string) *Client    { return newClient(providers.Bedrock, apiKey) }
func Cerebras(apiKey string) *Client   { return newClient(providers.Cerebras, apiKey) }
func Cohere(apiKey string) *Client     { return newClient(providers.Cohere, apiKey) }
func Deepseek(apiKey string) *Client   { return newClient(providers.Deepseek, apiKey) }
func Doubao(apiKey string) *Client     { return newClient(providers.Doubao, apiKey) }
func Ernie(apiKey string) *Client      { return newClient(providers.Ernie, apiKey) }
func Fireworks(apiKey string) *Client  { return newClient(providers.Fireworks, apiKey) }
func Google(apiKey string) *Client     { return newClient(providers.Google, apiKey) }
func Grok(apiKey string) *Client       { return newClient(providers.Grok, apiKey) }
func Groq(apiKey string) *Client       { return newClient(providers.Groq, apiKey) }
func Inworld(apiKey string) *Client    { return newClient(providers.Inworld, apiKey) }
func Jan(apiKey string) *Client        { return newClient(providers.Jan, apiKey) }
func Llamacpp(apiKey string) *Client   { return newClient(providers.Llamacpp, apiKey) }
func Lmstudio(apiKey string) *Client   { return newClient(providers.Lmstudio, apiKey) }
func Minimax(apiKey string) *Client    { return newClient(providers.Minimax, apiKey) }
func Mistral(apiKey string) *Client    { return newClient(providers.Mistral, apiKey) }
func Moonshot(apiKey string) *Client   { return newClient(providers.Moonshot, apiKey) }
func Ollama(apiKey string) *Client     { return newClient(providers.Ollama, apiKey) }
func Openai(apiKey string) *Client     { return newClient(providers.OpenAI, apiKey) }
func Openrouter(apiKey string) *Client { return newClient(providers.Openrouter, apiKey) }
func Perplexity(apiKey string) *Client { return newClient(providers.Perplexity, apiKey) }
func Pixverse(apiKey string) *Client   { return newClient(providers.Pixverse, apiKey) }
func Qwen(apiKey string) *Client       { return newClient(providers.Qwen, apiKey) }
func Recraft(apiKey string) *Client    { return newClient(providers.Recraft, apiKey) }
func Sambanova(apiKey string) *Client  { return newClient(providers.Sambanova, apiKey) }
func Together(apiKey string) *Client   { return newClient(providers.Together, apiKey) }
func Vertex(apiKey string) *Client     { return newClient(providers.Vertex, apiKey) }
func Vidu(apiKey string) *Client       { return newClient(providers.Vidu, apiKey) }
func Vllm(apiKey string) *Client       { return newClient(providers.Vllm, apiKey) }
func Workersai(apiKey string) *Client  { return newClient(providers.Workersai, apiKey) }
func Yi(apiKey string) *Client         { return newClient(providers.Yi, apiKey) }
func Zhipu(apiKey string) *Client      { return newClient(providers.Zhipu, apiKey) }

// AddHeader attaches a custom HTTP header to every request for this
// client; calls accumulate. Applied before the provider auth header,
// so a gateway header (e.g. cf-aig-authorization) rides alongside the
// provider key. Returns the same *Client for chaining.
func (c *Client) AddHeader(name, value string) *Client {
	if c.provider.headers == nil {
		c.provider.headers = map[string]string{}
	}
	c.provider.headers[name] = value
	return c
}

// BaseURL overrides the provider's default endpoint root for this
// client. Required for providers whose default base URL is a
// template the caller must substitute (e.g. Vertex AI) and
// to point an OpenAI-compatible provider or gateway at a self-hosted
// endpoint. Returns the same *Client for chaining.
func (c *Client) BaseURL(url string) *Client {
	c.provider.baseURL = url
	return c
}

// HTTPClient sets the HTTP client that sends every provider request
// of this client and of every job handle it returns. The client owns
// proxy, certificates, mutual TLS and redirects. The Timeout setting
// still applies. nil restores the default client. Returns the same
// *Client for chaining.
func (c *Client) HTTPClient(client *http.Client) *Client {
	c.provider.httpClient = client
	return c
}

// Timeout sets how long this client waits for the next bytes from
// the provider before the request fails with a timeout error. The
// wait covers the response headers and every gap between body
// chunks, so a long healthy stream never times out. Zero or less
// disables it. Returns the same *Client for chaining.
func (c *Client) Timeout(d time.Duration) *Client {
	if d <= 0 {
		d = -1 // Provider.Timeout: zero means the default, negative disables
	}
	c.provider.timeout = d
	return c
}

// === *Text — ChatCompletion builder ===

// Text accumulates configuration for a ChatCompletion
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Text struct {
	client           *Client
	middleware       []MiddlewareFn
	cacheTTL         *time.Duration
	caching          bool
	files            []File
	frequencyPenalty *float64
	history          []Message
	parts            []Part
	maxTokens        *int
	model            string
	presencePenalty  *float64
	protocol         string
	raw              bool
	reasoningEffort  *string
	tools            []ToolDefinition
	safetySettings   []SafetySetting
	schema           string
	seed             *int64
	stopSequences    []string
	system           string
	temperature      *float64
	thinkingBudget   *int
	thinkingType     *string
	topK             *int
	topP             *float64
}

func (b *Text) AddMiddleware(fns ...MiddlewareFn) *Text {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}

// CacheTTL sets how long the cache that Caching creates for this call lives.
// Only resource caching (Google) creates a cache and reads it; without it
// the provider's default TTL applies. Other providers ignore it. The TTL
// is a positive whole number of seconds; any other value fails the call
// with a validation error on the TTL.
func (b *Text) CacheTTL(d time.Duration) *Text { out := *b; v := d; out.cacheTTL = &v; return &out }
func (b *Text) Caching() *Text                 { out := *b; out.caching = true; return &out }
func (b *Text) File(id string) *Text {
	out := *b
	out.files = append(append([]File{}, b.files...), File{ID: id})
	return &out
} // ordered
func (b *Text) FrequencyPenalty(v float64) *Text {
	out := *b
	x := v
	out.frequencyPenalty = &x
	return &out
}

// History replaces the conversation history for this call.
//
// ADR-085 RSN-005 — a message you author here carries no captured
// provider payload, so an assistant turn with tool calls is rebuilt from
// its role, content and tool calls alone, and any reasoning the provider
// returned with that turn is absent from the next request. To preserve
// it, pass back the messages this SDK produced rather than
// reconstructing them by hand.
func (b *Text) History(msgs ...Message) *Text {
	out := *b
	out.history = append([]Message{}, msgs...)
	return &out
}
func (b *Text) Image(mime string, data []byte) *Text {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Image: &MediaRef{MimeType: mime, Bytes: data}})
	return &out
}                                       // ordered
func (b *Text) MaxTokens(n int) *Text   { out := *b; v := n; out.maxTokens = &v; return &out }
func (b *Text) Model(name string) *Text { out := *b; out.model = name; return &out }
func (b *Text) PresencePenalty(v float64) *Text {
	out := *b
	x := v
	out.presencePenalty = &x
	return &out
}
func (b *Text) Protocol(name string) *Text { out := *b; out.protocol = name; return &out }
func (b *Text) Raw() *Text                 { out := *b; out.raw = true; return &out }
func (b *Text) ReasoningEffort(level string) *Text {
	out := *b
	v := level
	out.reasoningEffort = &v
	return &out
}

// Request replaces this call's request with req: its model, system prompt,
// messages, tools, schema and options. It drops what the chain set
// before it, the text, image and file parts included; a chain method
// after it changes its own field. The prompt text, when not empty, is
// a final user turn after req's messages. The send settings (caching
// and its TTL, middleware, raw) and the protocol are kept.
func (b *Text) Request(req Request) *Text { out := *b; out.setRequest(req); return &out }
func (b *Text) SafetySettings(s []SafetySetting) *Text {
	out := *b
	out.safetySettings = s
	return &out
}
func (b *Text) Schema(s string) *Text { out := *b; out.schema = s; return &out }
func (b *Text) Seed(n int64) *Text    { out := *b; v := n; out.seed = &v; return &out }
func (b *Text) StopSequences(seqs ...string) *Text {
	out := *b
	out.stopSequences = append([]string{}, seqs...)
	return &out
}
func (b *Text) System(s string) *Text       { out := *b; out.system = s; return &out }
func (b *Text) Temperature(t float64) *Text { out := *b; v := t; out.temperature = &v; return &out }
func (b *Text) Text(s string) *Text {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Text: s})
	return &out
}                                          // ordered
func (b *Text) ThinkingBudget(n int) *Text { out := *b; v := n; out.thinkingBudget = &v; return &out }

// ThinkingType sets the thinking mode: adaptive, enabled, disabled or between_tools.
// Anthropic sends it as thinking.type, and it wins over the type that
// ReasoningEffort or ThinkingBudget would send. Which model accepts which
// mode is the provider's call; an unknown mode fails before send.
func (b *Text) ThinkingType(mode string) *Text {
	out := *b
	v := mode
	out.thinkingType = &v
	return &out
}
func (b *Text) TopK(n int) *Text     { out := *b; v := n; out.topK = &v; return &out }
func (b *Text) TopP(v float64) *Text { out := *b; x := v; out.topP = &x; return &out }

// === *Image — ImageGeneration builder ===

// Image accumulates configuration for a ImageGeneration
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Image struct {
	client         *Client
	middleware     []MiddlewareFn
	aspectRatio    string
	background     string
	count          *int
	parts          []Part
	imageSize      string
	includeText    bool
	mask           *MediaRef
	model          string
	outputFormat   string
	quality        string
	raw            bool
	safetySettings []SafetySetting
	extraFields    map[string]any
}

func (b *Image) AddMiddleware(fns ...MiddlewareFn) *Image {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}

// AspectRatio sets the output aspect ratio, such as "16:9". The SDK sends a ratio the
// model does not list; if the provider rejects it, the error names the
// catalogue fact. On a video, OpenRouter, Grok, Veo and Gemini Omni send it;
// for other video providers the SDK rejects it before send.
func (b *Image) AspectRatio(r string) *Image { out := *b; out.aspectRatio = r; return &out }
func (b *Image) Background(s string) *Image  { out := *b; out.background = s; return &out }
func (b *Image) Count(n int) *Image          { out := *b; v := n; out.count = &v; return &out }
func (b *Image) Image(mime string, data []byte) *Image {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Image: &MediaRef{MimeType: mime, Bytes: data}})
	return &out
}                                          // ordered
func (b *Image) ImageSize(s string) *Image { out := *b; out.imageSize = s; return &out }
func (b *Image) IncludeText() *Image       { out := *b; out.includeText = true; return &out }
func (b *Image) Mask(mime string, data []byte) *Image {
	out := *b
	out.mask = &MediaRef{MimeType: mime, Bytes: append([]byte(nil), data...)}
	return &out
}
func (b *Image) Model(name string) *Image     { out := *b; out.model = name; return &out }
func (b *Image) OutputFormat(s string) *Image { out := *b; out.outputFormat = s; return &out }
func (b *Image) Quality(s string) *Image      { out := *b; out.quality = s; return &out }
func (b *Image) Raw() *Image                  { out := *b; out.raw = true; return &out }
func (b *Image) SafetySettings(s []SafetySetting) *Image {
	out := *b
	out.safetySettings = s
	return &out
}
func (b *Image) Text(s string) *Image {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Text: s})
	return &out
} // ordered

// === *Music — MusicGeneration builder ===

// Music accumulates configuration for a MusicGeneration
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Music struct {
	client     *Client
	middleware []MiddlewareFn
	parts      []Part
	model      string
	raw        bool
}

func (b *Music) AddMiddleware(fns ...MiddlewareFn) *Music {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}
func (b *Music) Lyrics(s string) *Music {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Lyrics: s})
	return &out
}                                         // ordered
func (b *Music) Model(name string) *Music { out := *b; out.model = name; return &out }
func (b *Music) Raw() *Music              { out := *b; out.raw = true; return &out }
func (b *Music) Text(s string) *Music {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Text: s})
	return &out
} // ordered

// === *Speech — SpeechGeneration builder ===

// Speech accumulates configuration for a SpeechGeneration
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Speech struct {
	client     *Client
	lines      []speechLine
	middleware []MiddlewareFn
	speakers   []speechSpeaker
	model      string
	style      string
	voice      string
}

// AddLine appends a line said by a declared speaker. Lines are spoken in call
// order. When lines are set, the text passed to Generate must be empty.
func (b *Speech) AddLine(speaker, text string) *Speech {
	out := *b
	out.lines = append(append([]speechLine{}, b.lines...), speechLine{Speaker: speaker, Text: text})
	return &out
} // ordered
func (b *Speech) AddMiddleware(fns ...MiddlewareFn) *Speech {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}

// AddSpeaker declares a named speaker and its voice for a multi-speaker speech
// request. Declare exactly 2 speakers, and do not set a Voice with them.
func (b *Speech) AddSpeaker(name, voice string) *Speech {
	out := *b
	out.speakers = append(append([]speechSpeaker{}, b.speakers...), speechSpeaker{Name: name, Voice: voice})
	return &out
} // ordered
// AddStyledLine appends a line said by a declared speaker in a delivery style, such as
// "calm and relaxed". Otherwise it works like AddLine.
func (b *Speech) AddStyledLine(speaker, style, text string) *Speech {
	out := *b
	out.lines = append(append([]speechLine{}, b.lines...), speechLine{Speaker: speaker, Style: style, Text: text})
	return &out
}                                           // ordered
func (b *Speech) Model(name string) *Speech { out := *b; out.model = name; return &out }

// Style sets the delivery style for a single-voice speech request, such as
// "cheerful". A model that does not take a style rejects it before send.
func (b *Speech) Style(s string) *Speech  { out := *b; out.style = s; return &out }
func (b *Speech) Voice(id string) *Speech { out := *b; out.voice = id; return &out }

// === *Transcription — Transcription builder ===

// Transcription accumulates configuration for a Transcription
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Transcription struct {
	client     *Client
	middleware []MiddlewareFn
	model      string
}

func (b *Transcription) AddMiddleware(fns ...MiddlewareFn) *Transcription {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}
func (b *Transcription) Model(name string) *Transcription { out := *b; out.model = name; return &out }

// === *Video — VideoGeneration builder ===

// Video accumulates configuration for a VideoGeneration
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Video struct {
	client             *Client
	middleware         []MiddlewareFn
	referenceImages    []MediaRef
	referenceImageURLs []string
	aspectRatio        string
	audio              *bool
	duration           int
	parts              []Part
	keepStored         bool
	lastFrame          *MediaRef
	model              string
	outputURI          string
	raw                bool
	resolution         string
}

func (b *Video) AddMiddleware(fns ...MiddlewareFn) *Video {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}

// AddReferenceImage appends an asset reference image, such as a person, character or
// product the video keeps. A model with a stated limit (Veo: 3) rejects
// more before send. Vertex Veo rejects it together with Image or LastFrame.
func (b *Video) AddReferenceImage(mime string, data []byte) *Video {
	out := *b
	out.referenceImages = append(append([]MediaRef{}, b.referenceImages...), MediaRef{MimeType: mime, Bytes: data})
	return &out
} // ordered
// AddReferenceImageURL appends an asset reference image given as an HTTPS URL. The provider
// fetches it; the SDK sends the URL as is. OpenRouter sends it; for other
// video providers the SDK rejects it before send. URL references follow
// the AddReferenceImage references and count toward the same limit.
func (b *Video) AddReferenceImageURL(url string) *Video {
	out := *b
	out.referenceImageURLs = append(append([]string{}, b.referenceImageURLs...), url)
	return &out
} // ordered
// AspectRatio sets the output aspect ratio, such as "16:9". The SDK sends a ratio the
// model does not list; if the provider rejects it, the error names the
// catalogue fact. On a video, OpenRouter, Grok, Veo and Gemini Omni send it;
// for other video providers the SDK rejects it before send.
func (b *Video) AspectRatio(r string) *Video { out := *b; out.aspectRatio = r; return &out }

// Audio turns the video's audio track on or off. Unset, the provider default
// applies. OpenRouter and Vertex Veo send it; for other video providers
// the SDK rejects it before send.
func (b *Video) Audio(on bool) *Video { out := *b; out.audio = &on; return &out }

// Duration sets the video length in whole seconds; 0 means the provider default.
// OpenRouter, Grok and Veo send it; for other video providers the SDK
// rejects it before send. The SDK rejects a negative value and sends a
// value above the model's maximum.
func (b *Video) Duration(seconds int) *Video { out := *b; out.duration = seconds; return &out }
func (b *Video) Image(mime string, data []byte) *Video {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Image: &MediaRef{MimeType: mime, Bytes: data}})
	return &out
} // ordered
// KeepStored keeps the stored video job after Wait has the video. By default Wait
// deletes it on providers that store jobs (Gemini Omni). The handle records
// the choice, so a resumed Wait applies it.
func (b *Video) KeepStored() *Video { out := *b; out.keepStored = true; return &out }

// LastFrame sets the final frame a video ends on. Send it with a first frame (Image)
// on a model that takes a last frame; otherwise it is rejected before send.
func (b *Video) LastFrame(mime string, data []byte) *Video {
	out := *b
	out.lastFrame = &MediaRef{MimeType: mime, Bytes: append([]byte(nil), data...)}
	return &out
}
func (b *Video) Model(name string) *Video    { out := *b; out.model = name; return &out }
func (b *Video) OutputURI(uri string) *Video { out := *b; out.outputURI = uri; return &out }
func (b *Video) Raw() *Video                 { out := *b; out.raw = true; return &out }

// Resolution sets the video resolution, such as "720p". OpenRouter, Grok, Veo and
// Gemini Omni send it; for other video providers the SDK rejects it before
// send. The SDK sends a resolution the model does not list; if the provider
// rejects it, the error names the catalogue fact.
func (b *Video) Resolution(r string) *Video { out := *b; out.resolution = r; return &out }
func (b *Video) Text(s string) *Video {
	out := *b
	out.parts = append(append([]Part{}, b.parts...), Part{Text: s})
	return &out
} // ordered

// === *Agent — ToolCalling builder ===

// Agent accumulates configuration for a ToolCalling
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Agent struct {
	client            *Client
	middleware        []MiddlewareFn
	tools             []Tool
	cacheTTL          *time.Duration
	caching           bool
	frequencyPenalty  *float64
	history           []Message
	maxTokens         *int
	maxToolIterations *int
	model             string
	presencePenalty   *float64
	raw               bool
	reasoningEffort   *string
	safetySettings    []SafetySetting
	seed              *int64
	stopSequences     []string
	system            string
	temperature       *float64
	thinkingBudget    *int
	thinkingType      *string
	topK              *int
	topP              *float64
	state             *agentState
}

func (b *Agent) AddMiddleware(fns ...MiddlewareFn) *Agent {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	out.state = nil
	return &out
}
func (b *Agent) AddTool(t Tool) *Agent {
	out := *b
	out.tools = append(append([]Tool{}, b.tools...), t)
	out.state = nil
	return &out
}

// CacheTTL sets how long the cache that Caching creates for this call lives.
// Only resource caching (Google) creates a cache and reads it; without it
// the provider's default TTL applies. Other providers ignore it. The TTL
// is a positive whole number of seconds; any other value fails the call
// with a validation error on the TTL.
func (b *Agent) CacheTTL(d time.Duration) *Agent {
	out := *b
	v := d
	out.cacheTTL = &v
	out.state = nil
	return &out
}
func (b *Agent) Caching() *Agent { out := *b; out.caching = true; out.state = nil; return &out }
func (b *Agent) FrequencyPenalty(v float64) *Agent {
	out := *b
	x := v
	out.frequencyPenalty = &x
	out.state = nil
	return &out
}

// History replaces the conversation history for this call.
//
// ADR-085 RSN-005 — a message you author here carries no captured
// provider payload, so an assistant turn with tool calls is rebuilt from
// its role, content and tool calls alone, and any reasoning the provider
// returned with that turn is absent from the next request. To preserve
// it, pass back the messages this SDK produced rather than
// reconstructing them by hand.
func (b *Agent) History(msgs ...Message) *Agent {
	out := *b
	out.history = append([]Message{}, msgs...)
	out.state = nil
	return &out
}
func (b *Agent) MaxTokens(n int) *Agent {
	out := *b
	v := n
	out.maxTokens = &v
	out.state = nil
	return &out
}
func (b *Agent) MaxToolIterations(n int) *Agent {
	out := *b
	v := n
	out.maxToolIterations = &v
	out.state = nil
	return &out
}
func (b *Agent) Model(name string) *Agent { out := *b; out.model = name; out.state = nil; return &out }
func (b *Agent) PresencePenalty(v float64) *Agent {
	out := *b
	x := v
	out.presencePenalty = &x
	out.state = nil
	return &out
}
func (b *Agent) Raw() *Agent { out := *b; out.raw = true; out.state = nil; return &out }
func (b *Agent) ReasoningEffort(level string) *Agent {
	out := *b
	v := level
	out.reasoningEffort = &v
	out.state = nil
	return &out
}
func (b *Agent) SafetySettings(s []SafetySetting) *Agent {
	out := *b
	out.safetySettings = s
	out.state = nil
	return &out
}
func (b *Agent) Seed(n int64) *Agent { out := *b; v := n; out.seed = &v; out.state = nil; return &out }
func (b *Agent) StopSequences(seqs ...string) *Agent {
	out := *b
	out.stopSequences = append([]string{}, seqs...)
	out.state = nil
	return &out
}
func (b *Agent) System(s string) *Agent { out := *b; out.system = s; out.state = nil; return &out }
func (b *Agent) Temperature(t float64) *Agent {
	out := *b
	v := t
	out.temperature = &v
	out.state = nil
	return &out
}
func (b *Agent) ThinkingBudget(n int) *Agent {
	out := *b
	v := n
	out.thinkingBudget = &v
	out.state = nil
	return &out
}

// ThinkingType sets the thinking mode: adaptive, enabled, disabled or between_tools.
// Anthropic sends it as thinking.type, and it wins over the type that
// ReasoningEffort or ThinkingBudget would send. Which model accepts which
// mode is the provider's call; an unknown mode fails before send.
func (b *Agent) ThinkingType(mode string) *Agent {
	out := *b
	v := mode
	out.thinkingType = &v
	out.state = nil
	return &out
}
func (b *Agent) TopK(n int) *Agent { out := *b; v := n; out.topK = &v; out.state = nil; return &out }
func (b *Agent) TopP(v float64) *Agent {
	out := *b
	x := v
	out.topP = &x
	out.state = nil
	return &out
}

// === *Upload — FileUpload builder ===

// Upload accumulates configuration for a FileUpload
// call. Chain methods return new instances (immutable); skipped
// terminals live in hand-written text.go / image.go.
type Upload struct {
	client     *Client
	middleware []MiddlewareFn
	bytes      []byte
	filename   string
	mimeType   string
	path       string
}

func (b *Upload) AddMiddleware(fns ...MiddlewareFn) *Upload {
	out := *b
	out.middleware = append(append([]MiddlewareFn{}, b.middleware...), fns...)
	return &out
}
func (b *Upload) Bytes(data []byte) *Upload {
	out := *b
	out.bytes = append([]byte(nil), data...)
	return &out
}
func (b *Upload) Filename(name string) *Upload { out := *b; out.filename = name; return &out }
func (b *Upload) MimeType(mime string) *Upload { out := *b; out.mimeType = mime; return &out }
func (b *Upload) Path(p string) *Upload        { out := *b; out.path = p; return &out }
