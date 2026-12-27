package llmkit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"time"

	internalproviders "github.com/aktagon/llmkit-go/v5/internal/providers"
)

// legacyAgent manages multi-turn conversations with optional tool calling.
// req holds the system prompt, the tool definitions and the request-shaping
// options; each turn sends it with the history as its Messages (ADR-098
// RQC-001). tools holds the functions that run them, beside the Request
// (RQC-018).
// The history is the public []Message: an assistant turn the loop received
// carries its ProviderTurn (ADR-085) beside its parts, which stay what the
// loop reads to run tools.
type legacyAgent struct {
	provider Provider
	opts     *options
	req      Request
	tools    []Tool
	history  []Message
	// unsaved holds the complete turns of the last call, when it failed or
	// was stopped; nil after a call that succeeded (HANDOFF-105 F5, owner
	// decision 2; BUG-127).
	unsaved []Message
}

// newLegacyAgent creates a new agent for multi-turn conversations.
func newLegacyAgent(p Provider, req Request, tools []Tool, o *options) *legacyAgent {
	o.httpClient = requestClient(p)
	return &legacyAgent{
		provider: p,
		opts:     o,
		req:      req,
		tools:    tools,
	}
}

// Chat sends a message and returns the response, executing tool calls if needed.
//
// The request is prepared (validated, model resolved) with the user turn
// before the turn joins the history, so a rejected request leaves the history
// as it was (HANDOFF-105 F3). Every turn of the loop sends the same Request
// with a longer history, so one preparation holds for all of them.
//
// Chat is all-or-nothing (owner decision 4, HANDOFF-105 F4). The call builds
// its turns in a list of its own and adds them to the history only when it
// succeeds (HANDOFF-105 F5), so the history never holds a running call's
// turns: on any error it is what it was before the call. The error is the one
// that stopped the call, unwrapped, and the complete turns the call made, tool
// results included, are kept for UnsavedTurns (owner decision 2, F5): see
// completeTurns.
func (a *legacyAgent) chat(ctx context.Context, msg string) (Response, error) {
	return a.run(ctx, msg, turnIO{})
}

// run is chat with each turn sent as tio says: Prompt sends it one-shot,
// Stream streams it (ADR-111 AGS-003). The history rules are chat's.
func (a *legacyAgent) run(ctx context.Context, msg string, tio turnIO) (Response, error) {
	a.unsaved = nil
	cfg, ok := providerSpecs()[a.provider.Name]
	if !ok {
		return Response{}, &ValidationError{Field: "provider", Message: "unknown: " + a.provider.Name}
	}
	req := a.req
	req.Messages = append(slices.Clip(a.history), Message{Role: "user", Parts: textParts(msg)})
	req, err := prepareRequest(a.provider, cfg, req)
	if err != nil {
		return Response{}, err
	}
	history := slices.Clip(req.Messages[:len(a.history)])
	turns := slices.Clone(req.Messages[len(a.history):])
	resp, turns, last, err := a.runToolLoop(ctx, cfg, req, history, turns, tio)
	if err != nil {
		a.unsaved = completeTurns(turns)
		return resp, err
	}
	// The history is saved before the final turn end reaches the caller, so a
	// caller that stops there has a saved call (BUG-127). Nothing follows the
	// final turn end, so a stop there needs no handling.
	a.history = append(history, turns...)
	tio.send(AgentTurnEnd{Usage: last})
	return resp, nil
}

// completeTurns is turns without a trailing assistant turn that is not
// complete: a turn is complete when every tool call in it has a result. The
// dropped turn takes the results it already has with it, so the unsaved turns
// are always valid to send, and a retry asks the model again (BUG-127, owner,
// 2026-11-28). A tool that already ran is not undone.
func completeTurns(turns []Message) []Message {
	last := -1
	for i, m := range turns {
		if m.Role == "assistant" {
			last = i
		}
	}
	if last < 0 {
		return turns
	}
	answered := map[string]bool{}
	for _, m := range turns[last+1:] {
		for _, p := range m.Parts {
			if p.ToolResult != nil {
				answered[p.ToolResult.ToolUseID] = true
			}
		}
	}
	for _, p := range turns[last].Parts {
		if p.ToolCall != nil && !answered[p.ToolCall.ID] {
			return turns[:last]
		}
	}
	return turns
}

// turnIO says how a step sends its turn and reports what happens in it. The
// zero value is Agent.Prompt: a one-shot request, and no events.
type turnIO struct {
	// stream, when set, streams each turn's request with these stream facts.
	stream *internalproviders.StreamDef
	// locs are the stream locators read with stream.
	locs streamLocators
	// emit receives each Agent event; false means the caller stopped.
	emit func(AgentEvent) bool
}

// send hands ev to the caller. It reports false when the caller stopped.
func (t turnIO) send(ev AgentEvent) bool {
	return t.emit == nil || t.emit(ev)
}

// runToolLoop runs step until a turn asks for no tool, or until max
// iterations. req is the prepared Request; each turn sends it with the history
// and the call's turns so far, and returns those turns. Prompt and Stream both
// loop here (ADR-111 AGS-003 STEP-005); tio says how each turn is sent. On
// success it also returns the final turn's usage, for the final turn end that
// run sends once the history is saved.
func (a *legacyAgent) runToolLoop(ctx context.Context, cfg providerSpec, req Request, history, turns []Message, tio turnIO) (Response, []Message, Usage, error) {
	// Seeded from the first turn, not from a zero value: absorbing addition's
	// identity is a REPORTED zero, and an all-unreported seed would absorb every
	// turn to nothing (ADR-081 AVAIL-005).
	var totalUsage Usage
	usageSeeded := false

	for i := 0; i < a.opts.maxToolIterations; i++ {
		res, err := a.step(ctx, cfg, req, history, turns, tio)
		turns = res.turns
		if res.sent {
			// Accumulate usage through the shared reader, all six dimensions.
			if usageSeeded {
				totalUsage = accumulateUsage(totalUsage, res.resp.Usage)
			} else {
				totalUsage, usageSeeded = res.resp.Usage, true
			}
		}
		if err != nil {
			if res.roundTripFailed {
				return Response{}, turns, Usage{}, err
			}
			return Response{Usage: totalUsage}, turns, Usage{}, err
		}
		if res.done {
			resp := res.resp
			resp.Usage = totalUsage
			return resp, turns, res.resp.Usage, nil
		}
	}

	return Response{Usage: totalUsage}, turns, Usage{}, fmt.Errorf("max tool iterations (%d) reached", a.opts.maxToolIterations)
}

// stepResult is what one step returns beside its error.
type stepResult struct {
	// resp is the decoded turn, with that turn's usage alone.
	resp Response
	// turns is the call's turns, with this step's assistant turn and tool
	// results appended.
	turns []Message
	// sent is set once the round trip returned a decoded turn.
	sent bool
	// roundTripFailed is set when the request could not be sent or its reply
	// not decoded; Prompt then returns a zero Response, as it always has.
	roundTripFailed bool
	// done is set when the turn asked for no tool: the call is finished. Its
	// turn end is not sent yet: run sends it once the history is saved.
	done bool
}

// step is one turn of the agent loop (ADR-111 AGS-003, ADR-088 STEP-001..003):
// one provider round trip plus the tool runs that turn asks for. The context
// is passed per call, and every failure is returned.
func (a *legacyAgent) step(ctx context.Context, cfg providerSpec, req Request, history, turns []Message, tio turnIO) (stepResult, error) {
	res := stepResult{turns: turns}

	// Build the request through the shared encoder (ADR-026 PIPE-001,
	// ADR-098 RQC-001, RQC-017): the agent constructs no body of its own.
	// Its history becomes the Request's Messages, and encodeChat checks
	// every turn before the pre hook fires, as on the Text/batch path.
	req.Messages = append(slices.Clip(history), turns...)
	chat, err := encodeChat(a.provider, cfg, req)
	if err != nil {
		return res, err
	}
	model, body := chat.req.Model, chat.body
	headers := sendHeaders(a.provider, cfg, chat.content)

	llmEvent := Event{
		Op:            OpLLMRequest,
		Provider:      a.provider.Name,
		Model:         model,
		ModelUnlisted: !chatModelListed(a.provider.Name, model),
	}
	llmStart := time.Now()
	if err := firePre(ctx, a.opts.middleware, llmEvent); err != nil {
		return res, err
	}
	failPost := func(err error) {
		postEv := llmEvent
		postEv.Err = err
		postEv.Duration = time.Since(llmStart)
		firePost(ctx, a.opts.middleware, postEv)
	}

	// Caching is a shared request-construction step (ADR-026): applied on
	// every send path by construction, not just Text. Before this, a
	// .caching() agent silently paid full input price every turn (BUG-004).
	// It runs after the pre hook, as on Text and stream.
	if a.opts.caching {
		if err := applyCaching(ctx, body, a.provider, model, a.opts, cfg); err != nil {
			failPost(err)
			return res, err
		}
	}

	resp, err := a.roundTrip(ctx, cfg, model, body, headers, tio)
	if err != nil {
		failPost(err)
		res.roundTripFailed = true
		return res, err
	}
	res.resp, res.sent = resp, true

	postEv := llmEvent
	postEv.Usage = resp.Usage
	postEv.Duration = time.Since(llmStart)
	firePost(ctx, a.opts.middleware, postEv)

	// Record the assistant turn as the response's parts: its text and its
	// tool calls, in the order the provider sent them (owner decision 1,
	// HANDOFF-105 F4). ProviderTurn is the same turn as the provider wrote
	// it, and is what the NEXT request sends (ADR-085). Before F4 the loop
	// kept only the tool calls of a tool turn, which dropped the model's
	// text beside them.
	res.turns = append(res.turns, Message{
		Role:         "assistant",
		Parts:        resp.Parts,
		ProviderTurn: resp.ProviderTurn,
	})

	// Execute tools and record results.
	calls := resp.ToolCalls()
	for _, tc := range calls {
		if !tio.send(AgentToolCall{Call: tc}) {
			return res, errStreamStopped
		}
		// One ToolResult per call: the history turn and the streamed event
		// carry the same value, error flag included (ADR-088 STEP-020).
		result, err := a.runTool(ctx, model, tc)
		if err != nil {
			return res, err
		}
		res.turns = append(res.turns, toolResultMessage(result))
		if !tio.send(AgentToolResult{Result: result}) {
			return res, errStreamStopped
		}
	}
	if len(calls) == 0 {
		res.done = true
		return res, nil
	}
	if !tio.send(AgentTurnEnd{Usage: resp.Usage}) {
		return res, errStreamStopped
	}
	return res, nil
}

// roundTrip sends one turn's body and decodes the reply with the one-shot
// decoder, DecodeResponse (ADR-076 SYM-004): usage, the parts in wire order
// and the provider's own turn all come from it, so the loop reads no field of
// its own. A streamed turn decodes the body rebuilt from its frames (ADR-111
// TRB-004).
func (a *legacyAgent) roundTrip(ctx context.Context, cfg providerSpec, model string, body map[string]any, headers map[string]string, tio turnIO) (Response, error) {
	if tio.stream != nil {
		return a.streamRoundTrip(ctx, cfg, model, body, headers, tio)
	}
	jsonBody, err := marshalWire(body)
	if err != nil {
		return Response{}, fmt.Errorf("marshal request: %w", err)
	}

	url := sendURL(a.provider, cfg, requestPath(cfg, model))
	var respBody []byte
	if cfg.AuthScheme == internalproviders.AuthSigV4 {
		region := os.Getenv(cfg.RegionEnvVar)
		secretKey := os.Getenv(cfg.SecretKeyEnvVar)
		sessionToken := os.Getenv(cfg.SessionTokenEnvVar)
		respBody, err = doSigV4Post(ctx, a.opts.httpClient, a.provider.Name, noStep, url, jsonBody, a.provider.APIKey, secretKey, sessionToken, region, cfg.ServiceName, a.provider.Headers)
	} else {
		respBody, err = doPost(ctx, a.opts.httpClient, a.provider.Name, noStep, url, jsonBody, headers)
	}
	if err != nil {
		return Response{}, err
	}
	return decodeResponseRaw(a.provider.Name, cfg.ChatWireShape, respBody, a.opts.raw)
}

// runTool runs one tool call between its tool_call middleware events and
// returns its result (ADR-088 Amendment 1). It is the one place the loop
// builds a ToolResult (STEP-020).
//
// A tool that returns an error and a tool nobody registered both give an
// error result the model reads: the text starts with "error: " and IsError is
// set. Both fire the pre and the post event, and the post event carries the
// error (STEP-018). A panic in a tool is not recovered: it unwinds to the
// caller (STEP-017).
//
// runTool returns an error, and no result, in two cases: a middleware veto,
// and a context that is done by the time the tool returns. A tool receives no
// context, so the loop checks after the tool ran; cancellation is never sent
// to the model as a result (STEP-017).
func (a *legacyAgent) runTool(ctx context.Context, model string, tc ToolCall) (ToolResult, error) {
	input := toolCallArgs(tc)
	toolEv := Event{
		Op:       OpToolCall,
		Provider: a.provider.Name,
		Model:    model,
		Tool:     tc.Name,
		Args:     input,
	}
	toolStart := time.Now()
	if err := firePre(ctx, a.opts.middleware, toolEv); err != nil {
		return ToolResult{}, err
	}
	post := func(output string, err error) {
		postEv := toolEv
		postEv.Result = output
		postEv.Err = err
		postEv.Duration = time.Since(toolStart)
		firePost(ctx, a.opts.middleware, postEv)
	}

	var output string
	var runErr error
	if tool := a.findTool(tc.Name); tool == nil {
		// The name is written as the model sent it, the same bytes in every
		// SDK; %q would escape it.
		runErr = errors.New(`unknown tool "` + tc.Name + `"`)
	} else {
		output, runErr = tool.Run(input)
		if err := ctx.Err(); err != nil {
			post("", err)
			return ToolResult{}, err
		}
	}
	if runErr != nil {
		output = fmt.Sprintf("error: %v", runErr)
	}
	post(output, runErr)
	return ToolResult{ToolUseID: tc.ID, Content: output, IsError: runErr != nil}, nil
}

// textParts is one text part, or none for empty text: Go's Part cannot
// carry an empty text (ADR-100 MSG-006), and a turn with no parts sends ""
// as before.
func textParts(text string) []Part {
	if text == "" {
		return nil
	}
	return []Part{{Text: text}}
}

// toolCallArgs is the tool call's input as the argument map Tool.Run takes.
// Input that is absent or not a JSON object is a nil map, as before F4 and as
// in the TypeScript and Rust agents (ADR-020): the decoder already rejected
// arguments that are not JSON.
func toolCallArgs(tc ToolCall) map[string]any {
	var value any
	if err := json.Unmarshal(tc.Input, &value); err != nil {
		return nil
	}
	args, _ := value.(map[string]any)
	return args
}

// toolResultMessage is the tool turn the loop writes for one result. The
// Agent writes one tool turn per result (ADR-100 MSG-009).
func toolResultMessage(result ToolResult) Message {
	return Message{Role: "tool", Parts: []Part{{ToolResult: &result}}}
}

func (a *legacyAgent) findTool(name string) *Tool {
	for i := range a.tools {
		if a.tools[i].Name == name {
			return &a.tools[i]
		}
	}
	return nil
}
