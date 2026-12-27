package llmkit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"

	internalproviders "github.com/aktagon/llmkit-go/v5/internal/providers"
	"github.com/aktagon/llmkit-go/v5/providers"
)

// Catalogue error sentinels (ADR-019). Provider live calls map to:
//   - ErrModelsNotSupported: provider lacks hasModelsEndpoint
//     (no /v1/models route; nothing to fetch). Also returned by Vertex
//     and Bedrock until their dedicated parsers land.
//   - ErrModelsScope: HTTP 403 whose body mentions scope (OpenAI's
//     api.model.read scope is the canonical case).
//   - ErrModelsUnavailable: any other non-2xx response or network
//     failure during a live HTTP call.
var (
	ErrModelsNotSupported = errors.New("llmkit: provider does not expose a models endpoint")
	ErrModelsUnavailable  = errors.New("llmkit: provider models endpoint unavailable")
	ErrModelsScope        = errors.New("llmkit: api key lacks scope for models endpoint")
)

// scopeBodyRegex flags OpenAI-style "missing scope" 403 envelopes so the
// runtime can map them to ErrModelsScope (a documented user-correctable
// state) rather than the generic ErrModelsUnavailable.
var scopeBodyRegex = regexp.MustCompile(`(?i)scope|permission`)

// classifyCatalogueErr maps the three sentinel values to the wire-format
// discriminant carried in ProviderError.Kind (ADR-019 Amendment 1). Lets
// consumers branch typed on .Kind in any SDK with a single string compare.
// Unknown errors fall back to "unavailable" — the safer default since
// "scope" implies a documented retry path that doesn't apply.
func classifyCatalogueErr(err error) string {
	switch {
	case errors.Is(err, ErrModelsNotSupported):
		return "not_supported"
	case errors.Is(err, ErrModelsScope):
		return "scope"
	default:
		return "unavailable"
	}
}

// filterByCapability returns the records whose Capabilities slice
// contains c; an empty c means no filter. Always returns a fresh slice
// so callers cannot mutate the input. The single capability predicate
// (HANDOFF-036 A4): shared by the scoped live list (runList) and —
// through runList — the live aggregate (runLive). Get stays an
// unfiltered point lookup by id.
func filterByCapability(models []ModelInfo, c Capability) []ModelInfo {
	out := make([]ModelInfo, 0, len(models))
	for _, m := range models {
		if c == "" {
			out = append(out, m)
			continue
		}
		for _, mc := range m.Capabilities {
			if mc == c {
				out = append(out, m)
				break
			}
		}
	}
	return out
}

// runLive aggregates live results across providers. Per ADR-019 the
// configured set is filtered through *Providers.eligible() — providers
// with both credentials configured and hasModelsEndpoint declared.
// Errors land in result.Errors (typed ProviderError per Amendment 1);
// capFilter is applied per-provider inside runList (HANDOFF-036 A4).
func (b *Models) runLive(ctx context.Context) (LiveResult, error) {
	configured := b.client.Providers.eligible()
	var (
		all  []ModelInfo
		errs = map[string]ProviderError{}
	)
	for _, p := range configured {
		models, err := b.Provider(p).runList(ctx)
		if err != nil {
			// ADR-019 Amendment 1: structured discriminant + message.
			errs[p.Name] = ProviderError{Kind: classifyCatalogueErr(err), Message: err.Error()}
			continue
		}
		all = append(all, models...)
	}
	sort.SliceStable(all, func(i, j int) bool {
		if all[i].Provider.Name != all[j].Provider.Name {
			return all[i].Provider.Name < all[j].Provider.Name
		}
		return all[i].ID < all[j].ID
	})
	return LiveResult{Models: all, Errors: errs}, nil
}

// runList returns the provider's model list, enriched with the
//
// (WithCapability composes with Provider(p).List — HANDOFF-036 A4; Get
// stays an unfiltered point lookup by id). A list younger than one hour
// comes from the client's cache unless Fresh() is set (ADR-102 MPT-005);
// otherwise the live call runs and a successful result refills the cache.
func (b *ScopedModels) runList(ctx context.Context) ([]ModelInfo, error) {
	records, ok := b.cached()
	if !ok {
		var err error
		if records, err = b.fetchList(ctx); err != nil {
			return nil, err
		}
		b.client.modelCache.put(b.cacheKey(), records)
	}
	return filterByCapability(b.enrich(records), b.capFilter), nil
}

// cached returns the provider's cached records, unless the chain asked for
// a fresh call.
func (b *ScopedModels) cached() ([]internalproviders.ParsedModelRecord, bool) {
	if b.fresh {
		return nil, false
	}
	return b.client.modelCache.get(b.cacheKey())
}

// cacheKey names the cached list by the provider and the base URL and API
// key the live call is sent with (owner, 2026-11-01), so a client pointed
// at another endpoint or key never reads a list fetched for the old one.
// The key stays in memory only.
func (b *ScopedModels) cacheKey() string {
	p := b.client.provider.toProvider("")
	base := p.baseURLOverride()
	if base == "" {
		base = providerSpecs()[b.target.Name].BaseURL
	}
	return b.target.Name + "\x00" + base + "\x00" + p.APIKey
}

// fetchList performs the single-provider live HTTP call. Paginates per the
// catalogue config until the parser reports no next cursor. Middleware
// fires once per call (not once per page) — pre fires before the first
// request, post fires after the final page (or first error). A list served
// from the cache makes no call and fires no event.
func (b *ScopedModels) fetchList(ctx context.Context) ([]internalproviders.ParsedModelRecord, error) {
	cfg, ok := catalogueByProvider[b.target.Name]
	if !ok {
		return nil, ErrModelsNotSupported
	}
	pcfg, pok := providerSpecs()[b.target.Name]
	if !pok {
		return nil, ErrModelsNotSupported
	}
	provider := b.client.provider.toProvider("")
	httpClient := requestClient(provider)

	baseEvent := Event{
		Op:       OpModelsList,
		Provider: b.target.Name,
	}
	// Client-scoped hooks (telemetry, ADR-054) observe catalogue calls too
	// (HANDOFF-036 A3); the Swift seam is the reference.
	mws := b.client.middleware
	start := time.Now()
	if err := firePre(ctx, mws, baseEvent); err != nil {
		return nil, err
	}
	out, err := paginate(ctx, httpClient, provider, pcfg, cfg, "")
	post := baseEvent
	post.Err = err
	post.Duration = time.Since(start)
	firePost(ctx, mws, post)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// runGet returns one model record by ID. A fresh cached list that holds
// the ID answers without a call (ADR-102 MPT-005); otherwise the live
// point lookup runs. URL shapes pinned in plan 025: Anthropic /v1/models/{id}, OpenAI /v1/models/{id}, Google
// /v1beta/models/{id} (the parser strips models/ from the response, but
// the URL itself uses the bare ID — verified live 2026-05-20). Vertex +
// Bedrock fall through ErrModelsNotSupported until their parsers land.
func (b *ScopedModels) runGet(ctx context.Context, id string) (ModelInfo, error) {
	if records, ok := b.cached(); ok {
		for _, rec := range records {
			if rec.ID == id {
				return b.enrich([]internalproviders.ParsedModelRecord{rec})[0], nil
			}
		}
	}
	cfg, ok := catalogueByProvider[b.target.Name]
	if !ok {
		return ModelInfo{}, ErrModelsNotSupported
	}
	if cfg.ParserKind == "ParseVertexModels" || cfg.ParserKind == "ParseBedrockModels" {
		return ModelInfo{}, ErrModelsNotSupported
	}
	pcfg, pok := providerSpecs()[b.target.Name]
	if !pok {
		return ModelInfo{}, ErrModelsNotSupported
	}
	provider := b.client.provider.toProvider("")
	httpClient := requestClient(provider)

	baseEvent := Event{
		Op:       OpModelsList,
		Provider: b.target.Name,
		Model:    id,
	}
	// Client-scoped hooks observe catalogue calls (HANDOFF-036 A3).
	mws := b.client.middleware
	start := time.Now()
	if err := firePre(ctx, mws, baseEvent); err != nil {
		return ModelInfo{}, err
	}
	body, status, replyHeaders, herr := doGetRaw(ctx, httpClient, buildCatalogueURL(provider, pcfg, cfg.Endpoint+"/"+id), buildCatalogueHeaders(provider, pcfg))
	mapped := mapCatalogueHTTPErr(b.target.Name, status, replyHeaders, body, herr)
	post := baseEvent
	post.Err = mapped
	post.Duration = time.Since(start)
	firePost(ctx, mws, post)
	if mapped != nil {
		return ModelInfo{}, mapped
	}
	rec, perr := parseSingleRecord(cfg.ParserKind, body)
	if perr != nil {
		return ModelInfo{}, fmt.Errorf("%w: %v", ErrModelsUnavailable, perr)
	}
	infos := b.enrich([]internalproviders.ParsedModelRecord{rec})
	return infos[0], nil
}

// paginate walks every page for the provider per its declared pagination
// style. The parser returns NextCursor uniformly — empty means stop —
// so the loop body stays shape-agnostic. cursor seeds the first call
// (always "") and is then read off each parsed page. A page that names a
// cursor this listing already sent ends the listing with ErrModelsUnavailable.
func paginate(ctx context.Context, httpClient *http.Client, p Provider, pcfg providerSpec, cfg catalogueConfig, cursor string) ([]internalproviders.ParsedModelRecord, error) {
	var all []internalproviders.ParsedModelRecord
	headers := buildCatalogueHeaders(p, pcfg)
	sent := map[string]bool{}
	for {
		sent[cursor] = true
		reqURL := listPageURL(p, pcfg, cfg, cursor)
		body, status, replyHeaders, herr := doGetRaw(ctx, httpClient, reqURL, headers)
		if mapped := mapCatalogueHTTPErr(pcfg.Name, status, replyHeaders, body, herr); mapped != nil {
			return nil, mapped
		}
		page, perr := dispatchParser(cfg.ParserKind, body)
		if perr != nil {
			return nil, fmt.Errorf("%w: %v", ErrModelsUnavailable, perr)
		}
		all = append(all, page.Records...)
		if page.NextCursor == "" {
			return all, nil
		}
		// A marker already sent would fetch a page already read, without end.
		if sent[page.NextCursor] {
			return nil, fmt.Errorf("%w: the provider repeated the page marker %q", ErrModelsUnavailable, page.NextCursor)
		}
		cursor = page.NextCursor
	}
}

// listPageURL is the URL of one list page: the endpoint, the provider's fixed
// list query (BUG-107: OpenRouter lists text-output models only without
// output_modalities=all), then the cursor. Get-by-id never sends the list query.
func listPageURL(p Provider, pcfg providerSpec, cfg catalogueConfig, cursor string) string {
	reqURL := buildCatalogueURL(p, pcfg, cfg.Endpoint)
	if cfg.ListQuery != "" {
		sep := "?"
		if strings.Contains(reqURL, "?") {
			sep = "&"
		}
		reqURL += sep + cfg.ListQuery
	}
	return appendCursor(reqURL, cfg.CursorParam, cursor)
}

// appendCursor splices the pagination cursor into the URL using the
// cursor query-param name carried by the generated catalogueConfig
// (ADR-067 Fix A). An empty cursor or an empty cursorParam
// (PaginationNone) leaves the URL unchanged. The runtime is responsible
// for opaque-token escaping so Google's nextPageToken (which may contain
// padding/= characters) round-trips correctly.
func appendCursor(rawURL, cursorParam, cursor string) string {
	if cursor == "" || cursorParam == "" {
		return rawURL
	}
	sep := "?"
	if strings.Contains(rawURL, "?") {
		sep = "&"
	}
	return rawURL + sep + cursorParam + "=" + url.QueryEscape(cursor)
}

// dispatchParser routes the response bytes to the parser variant declared
//
// ModelsParserKind instance in tbox + new case here. Vertex/Bedrock
// fall through to ErrModelsNotSupported pending dedicated parsers.
func dispatchParser(kind string, body []byte) (internalproviders.ParsedModelsPage, error) {
	switch kind {
	case "ParseAnthropicModels":
		return internalproviders.ParseAnthropicModelsResponse(body)
	case "ParseGoogleModels":
		return internalproviders.ParseGoogleModelsResponse(body)
	case "ParseOpenAICohortModels":
		return internalproviders.ParseOpenAICohortModelsResponse(body)
	default:
		return internalproviders.ParsedModelsPage{}, ErrModelsNotSupported
	}
}

// parseSingleRecord adapts the list-parsers to the *ScopedModels.Get
// path. Each provider returns the single record inline (no envelope) at
// /v1/models/{id} — wrap it into a one-record list and reuse the same
// parser to keep wire-format mapping single-sourced.
func parseSingleRecord(kind string, body []byte) (internalproviders.ParsedModelRecord, error) {
	switch kind {
	case "ParseAnthropicModels":
		page, err := internalproviders.ParseAnthropicModelsResponse(wrapInList(body, "data"))
		if err != nil || len(page.Records) == 0 {
			return internalproviders.ParsedModelRecord{}, fmt.Errorf("parse anthropic single record: %v", err)
		}
		return page.Records[0], nil
	case "ParseGoogleModels":
		page, err := internalproviders.ParseGoogleModelsResponse(wrapInList(body, "models"))
		if err != nil || len(page.Records) == 0 {
			return internalproviders.ParsedModelRecord{}, fmt.Errorf("parse google single record: %v", err)
		}
		return page.Records[0], nil
	case "ParseOpenAICohortModels":
		page, err := internalproviders.ParseOpenAICohortModelsResponse(wrapInList(body, "data"))
		if err != nil || len(page.Records) == 0 {
			return internalproviders.ParsedModelRecord{}, fmt.Errorf("parse openai single record: %v", err)
		}
		return page.Records[0], nil
	default:
		return internalproviders.ParsedModelRecord{}, ErrModelsNotSupported
	}
}

// wrapInList re-shapes a single-record JSON body into the listing
// envelope each parser expects. Avoids duplicating wire-format mapping
// just because Get() returns one record and List() returns many.
func wrapInList(body []byte, envelopeField string) []byte {
	return []byte(`{"` + envelopeField + `":[` + string(body) + `]}`)
}

// buildCatalogueURL returns base + endpoint. The key travels in the
// headers buildCatalogueHeaders builds, never in the URL.
func buildCatalogueURL(p Provider, pcfg providerSpec, endpoint string) string {
	base := p.baseURLOverride()
	if base == "" {
		base = pcfg.BaseURL
	}
	return base + endpoint
}

// buildCatalogueHeaders attaches the provider-appropriate auth header.
// Anthropic uses x-api-key (AuthHeaderAPIKey) + the anthropic-version
// required header; OpenAI uses Authorization: Bearer; Google uses
// x-goog-api-key (AuthHeaderAPIKey). Any other scheme gets no auth
// header here but still gets any RequiredHeader.
func buildCatalogueHeaders(p Provider, pcfg providerSpec) map[string]string {
	headers := map[string]string{}
	switch pcfg.AuthScheme {
	case internalproviders.AuthBearerToken:
		headers[pcfg.AuthHeader] = pcfg.AuthPrefix + " " + p.APIKey
	case internalproviders.AuthHeaderAPIKey:
		headers[pcfg.AuthHeader] = p.APIKey
	}
	if pcfg.RequiredHeader != "" {
		headers[pcfg.RequiredHeader] = pcfg.RequiredHeaderValue
	}
	mergeCallerHeaders(headers, p) // ADR-052: custom headers reach the catalogue path too.
	return headers
}

// mapCatalogueHTTPErr collapses transport + non-2xx outcomes into the
// catalogue sentinel taxonomy. Network failures (herr != nil) and any
// non-2xx are ErrModelsUnavailable by default; 403s whose body matches
// scope|permission are upgraded to ErrModelsScope so users see the
// documented "rotate the key with the right scope" message. A non-2xx error
// also wraps the reply's *APIError, so errors.As reads the provider's message,
// body and retry fields while errors.Is still matches the sentinel.
func mapCatalogueHTTPErr(provider string, status int, replyHeaders http.Header, body []byte, herr error) error {
	if herr != nil {
		return fmt.Errorf("%w: %v", ErrModelsUnavailable, herr)
	}
	if status >= 200 && status < 300 {
		return nil
	}
	apiErr := apiErrorFromReply(provider, noStep, status, replyHeaders, body)
	if status == 403 && scopeBodyRegex.Match(body) {
		return fmt.Errorf("%w: %w", ErrModelsScope, apiErr)
	}
	return fmt.Errorf("%w: %w", ErrModelsUnavailable, apiErr)
}

// enrich materialises ParsedModelRecord values into typed ModelInfo,
//
// (when Raw() was in the chain) the parser-captured Raw json. Unknown
// IDs surface with Capabilities == nil per ADR OQ-6.
func (b *ScopedModels) enrich(records []internalproviders.ParsedModelRecord) []ModelInfo {
	out := make([]ModelInfo, 0, len(records))
	for _, rec := range records {
		info := knownModelInfo(b.target.Name, rec.ID)
		// The provider's own name wins over the catalogue label.
		if rec.DisplayName != "" {
			info.DisplayName = rec.DisplayName
		}
		info.Description = rec.Description
		info.ContextWindow = rec.ContextWindow
		info.MaxOutput = rec.MaxOutput
		info.Created = int(rec.Created)
		if b.raw {
			// A copy: the record may be the cached one, which other
			// calls read.
			info.Raw = append(json.RawMessage(nil), rec.Raw...)
		}
		out = append(out, info)
	}
	return out
}

// KnownModels returns every model this SDK version states facts for under
// name, with the capabilities, hints and label the compiled catalogue holds
// (ADR-102 MPT-010). It needs no client, no API key and no network. The
// list is not proof that the provider serves a model; use
// Client.Models.Provider(p).List for that. The live fields (Description,
// ContextWindow, Raw and the rest) are empty, and Provider carries no API
// key. Sorted by ID; empty for a provider the catalogue states nothing for.
// Chat models appear only for providers with compiled chat facts (today
// Anthropic, Google and OpenAI); image, video, speech and music models appear
// for every provider that lists them.
func KnownModels(name providers.ProviderName) []ModelInfo {
	provider := string(name)
	var ids []string
	for id := range ontologyCapabilities[provider] {
		ids = append(ids, id)
	}
	if cfg := internalproviders.ImageGenConfig(provider); cfg != nil {
		for _, m := range cfg.Models {
			ids = append(ids, m.ModelID)
		}
	}
	if cfg := internalproviders.VideoGenConfig(provider); cfg != nil {
		for _, m := range cfg.Models {
			ids = append(ids, m.ModelID)
		}
	}
	if cfg := internalproviders.SpeechGenConfig(provider); cfg != nil {
		for _, m := range cfg.Models {
			ids = append(ids, m.ModelID)
		}
	}
	if cfg := internalproviders.MusicGenConfig(provider); cfg != nil {
		for _, m := range cfg.Models {
			ids = append(ids, m.ModelID)
		}
	}
	// Go strings order by bytes, the order every SDK uses.
	slices.Sort(ids)
	ids = slices.Compact(ids)
	out := make([]ModelInfo, 0, len(ids))
	for _, id := range ids {
		out = append(out, knownModelInfo(provider, id))
	}
	return out
}

// knownModelInfo is the one ModelInfo builder for a live list (enrich) and
// KnownModels: the ID, the provider without a key, and what the compiled
// catalogue states about the model. The live fields are left empty.
func knownModelInfo(provider, modelID string) ModelInfo {
	info := ModelInfo{
		ID:          modelID,
		Provider:    Provider{Name: provider},
		DisplayName: catalogueLabel(provider, modelID),
	}
	info.Image, info.Video, info.Speech, info.Music = catalogueHints(provider, modelID)
	// A model in the provider's image, speech, music or video list has that
	// capability (ADR-102 MPT-010); the hints are present exactly then. The
	// copy keeps the shared compiled slice unchanged.
	compiled := ontologyCapabilities[provider][modelID]
	caps := append([]Capability(nil), compiled...)
	derived := []struct {
		member bool
		cap    Capability
	}{
		{info.Image != nil, CapImageGeneration},
		{info.Speech != nil, CapSpeechGeneration},
		{info.Music != nil, CapMusicGeneration},
		{info.Video != nil, CapVideoGeneration},
	}
	for _, d := range derived {
		if d.member && !slices.Contains(caps, d.cap) {
			caps = append(caps, d.cap)
		}
	}
	slices.SortStableFunc(caps, func(a, b Capability) int {
		return slices.Index(capabilityOrder, a) - slices.Index(capabilityOrder, b)
	})
	if compiled != nil || len(caps) > 0 {
		info.Capabilities = caps
	}
	return info
}

// catalogueLabel is the first label the compiled catalogue states for the
// model: the chat table's, then the image, video, speech and music lists'.
// Empty when none states one.
func catalogueLabel(provider, modelID string) string {
	var labels []string
	for _, m := range compiledInModels {
		if m.Provider.Name == provider && m.ID == modelID {
			labels = append(labels, m.DisplayName)
		}
	}
	if cfg := internalproviders.ImageGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, imageModelID); ok {
			labels = append(labels, m.Label)
		}
	}
	if cfg := internalproviders.VideoGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, videoModelID); ok {
			labels = append(labels, m.Label)
		}
	}
	if cfg := internalproviders.SpeechGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, speechModelID); ok {
			labels = append(labels, m.Label)
		}
	}
	if cfg := internalproviders.MusicGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, musicModelID); ok {
			labels = append(labels, m.Label)
		}
	}
	for _, l := range labels {
		if l != "" {
			return l
		}
	}
	return ""
}

// catalogueHints is what the compiled catalogue states about modelID for
// image, video, speech and music generation (ADR-102 MPT-008, MPT-010).
// Each is nil when the capability's catalogue does not list the model.
func catalogueHints(provider, modelID string) (image *ImageHints, video *VideoHints, speech *SpeechHints, music *MusicHints) {
	if cfg := internalproviders.ImageGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, imageModelID); ok {
			image = imageHints(m)
		}
	}
	if cfg := internalproviders.VideoGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, videoModelID); ok {
			video = videoHints(m)
		}
	}
	if cfg := internalproviders.SpeechGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, speechModelID); ok {
			speech = speechHints(cfg, m)
		}
	}
	if cfg := internalproviders.MusicGenConfig(provider); cfg != nil {
		if m, ok := lookupModel(cfg.Models, modelID, musicModelID); ok {
			music = musicHints(m)
		}
	}
	return image, video, speech, music
}

// speechHints is the model's stated facts, plus the request options the
// SDK rejects before send for every model of this provider config:
// "speakers" when the config has no multi-speaker body, "style" when it
// carries no style. These are the config checks validateSpeechModel runs
// (ADR-102 MPT-010). Sorted.
func speechHints(cfg *internalproviders.SpeechGenDef, m *internalproviders.SpeechModelDef) *SpeechHints {
	rejects := []string{}
	if !cfg.MultiSpeaker {
		rejects = append(rejects, "speakers")
	}
	if !cfg.CarriesSpeechStyle {
		rejects = append(rejects, "style")
	}
	return &SpeechHints{Style: m.SupportsSpeechStyle, MaxSpeakers: m.MaxSpeakers, Rejects: rejects}
}

// musicHints copies one music model's facts. The list is a copy, so a
// caller cannot change the compiled facts.
func musicHints(m *internalproviders.MusicModelDef) *MusicHints {
	return &MusicHints{
		Lyrics:             m.SupportsLyrics,
		MaxDurationSeconds: m.MaxDurationSeconds,
		OutputFormats:      slices.Clone(m.AvailableOutputFormats),
		// Required on a music model (CR-008), so always yes or no.
		ImageInput: supportOf(m.SupportsImageInput),
	}
}

// supportOf maps a stated boolean fact to SupportYes or SupportNo.
func supportOf(stated bool) Support {
	if stated {
		return SupportYes
	}
	return SupportNo
}

// imageHints copies one image model's facts. The lists are copies, so a
// caller cannot change the compiled facts.
func imageHints(m *internalproviders.ImageModelDef) *ImageHints {
	return &ImageHints{
		AspectRatios:   slices.Clone(m.AspectRatios),
		Sizes:          slices.Clone(m.ImageSizes),
		ImageInput:     m.SupportsImageInput,
		MaxInputImages: m.MaxInputImages,
	}
}

// videoHints copies one video model's facts. The lists are copies, so a
// caller cannot change the compiled facts.
func videoHints(m *internalproviders.VideoModelDef) *VideoHints {
	return &VideoHints{
		Resolutions:        slices.Clone(m.Resolutions),
		AspectRatios:       slices.Clone(m.AspectRatios),
		MaxDurationSeconds: m.MaxDurationSeconds,
		ImageToVideo:       m.SupportsImageToVideo,
		LastFrame:          m.SupportsLastFrame,
		ReferenceImages:    m.SupportsReferenceImages,
		MaxInputImages:     m.MaxInputImages,
	}
}
