package llmkit

import (
	"context"
	"fmt"
	"iter"

	internalproviders "github.com/aktagon/llmkit-go/v5/internal/providers"
)

// AgentEvent is one event of an Agent stream: AgentTextDelta, AgentToolCall,
// AgentToolResult or AgentTurnEnd. Switch on the concrete type.
type AgentEvent interface {
	agentEvent()
}

// AgentTextDelta is a piece of the model's text, as it arrives.
type AgentTextDelta struct {
	Text string
}

// AgentToolCall is a complete tool call, sent once its turn has ended and
// before the tool runs.
type AgentToolCall struct {
	Call ToolCall
}

// AgentToolResult is a tool's result, sent after the tool ran.
type AgentToolResult struct {
	Result ToolResult
}

// AgentTurnEnd closes one turn: the provider's reply and the tool runs it
// asked for. Usage is that turn's usage alone.
type AgentTurnEnd struct {
	Usage Usage
}

func (AgentTextDelta) agentEvent()  {}
func (AgentToolCall) agentEvent()   {}
func (AgentToolResult) agentEvent() {}
func (AgentTurnEnd) agentEvent()    {}

// AgentStream is the trailing handle returned by *Agent.Stream. Range over
// Events() to receive each event as it happens; after the range loop ends
// without a break, Response() returns the same Response Prompt would return,
// with usage accumulated across turns, and Err() any error that ended the
// call.
//
//	s := c.Agent.AddTool(weather).Stream(ctx, "Weather in Paris?")
//	for ev, err := range s.Events() {
//	    if err != nil { return err }
//	    switch e := ev.(type) {
//	    case llmkit.AgentTextDelta:  fmt.Print(e.Text)
//	    case llmkit.AgentToolCall:   log.Println("call", e.Call.Name)
//	    case llmkit.AgentToolResult: log.Println("result", e.Result.Content)
//	    case llmkit.AgentTurnEnd:    log.Println("turn tokens", e.Usage.Output)
//	    }
//	}
//	resp := s.Response()
//
// Breaking the range loop stops the stream; Err() then returns nil. A tool
// runs only after the loop has taken its AgentToolCall, so a break at that
// event means the tool never runs. The call's turns join the Agent's history
// before the final AgentTurnEnd is yielded, so a break there leaves the call
// saved. An error, or an earlier break, leaves the history as it was and keeps
// the call's complete turns for UnsavedTurns, as a failed Prompt does. Tools
// that already ran are not undone.
type AgentStream struct {
	ctx      context.Context
	agent    *legacyAgent
	msg      string
	tio      turnIO
	resp     Response
	err      error
	consumed bool
}

// Stream sends a message as Prompt does, with each turn's reply streamed.
// The events arrive through the returned handle's Events().
func (b *Agent) Stream(ctx context.Context, msg string) *AgentStream {
	s := &AgentStream{ctx: ctx, msg: msg}
	if b.state == nil {
		if err := b.initAgent(); err != nil {
			s.err = err
			return s
		}
	}
	s.agent = b.state.agent
	// Every Stream call clears the unsaved turns of the call before, a call
	// rejected here included, as Prompt's run does (BUG-127).
	s.agent.unsaved = nil
	s.tio, s.err = streamTurnIO(s.agent.provider.Name)
	return s
}

// streamTurnIO selects the stream facts for an Agent stream. Agent.Stream
// needs the wire shape's turn-rebuild table: the tool calls are read from the
// rebuilt turn (ADR-111 AGS-001).
func streamTurnIO(provider string) (turnIO, error) {
	cfg, ok := providerSpecs()[provider]
	if !ok {
		return turnIO{}, &ValidationError{Field: "provider", Message: "unknown: " + provider}
	}
	if internalproviders.WireShapeTurnRebuild(cfg.ChatWireShape) == nil {
		return turnIO{}, &ValidationError{
			Field:   "chatWireShape",
			Message: fmt.Sprintf("Agent.Stream does not support wire shape %s yet; use Agent.Prompt", cfg.ChatWireShape),
		}
	}
	streamCfg, locs := streamSettings(provider, cfg)
	if streamCfg == nil {
		return turnIO{}, &ValidationError{Field: "provider", Message: "streaming not supported: " + provider}
	}
	return turnIO{stream: streamCfg, locs: locs}, nil
}

// Events returns the stream's events in order: text deltas as they arrive;
// once a turn's stream has ended, a tool call and its tool result for each
// tool the turn asked for; then the turn end with that turn's usage. An error
// is the last yield, with a nil event. Iterating a second time yields
// nothing.
func (s *AgentStream) Events() iter.Seq2[AgentEvent, error] {
	return func(yield func(AgentEvent, error) bool) {
		if s.consumed {
			return
		}
		s.consumed = true
		if s.err != nil {
			yield(nil, s.err)
			return
		}
		stopped := false
		tio := s.tio
		tio.emit = func(ev AgentEvent) bool {
			if !stopped && !yield(ev, nil) {
				stopped = true
			}
			return !stopped
		}
		resp, err := s.agent.run(s.ctx, s.msg, tio)
		s.resp = resp
		if stopped {
			return
		}
		if err != nil {
			s.err = err
			yield(nil, err)
		}
	}
}

// Response returns the final Response once Events() has been ranged over to
// the end; the zero value before.
func (s *AgentStream) Response() Response { return s.resp }

// Err returns the error that ended the stream, or nil.
func (s *AgentStream) Err() error { return s.err }

// streamRoundTrip sends one turn as a stream. Each text delta goes to the
// caller as it arrives; the turn rebuilt from the frames is decoded with the
// one-shot decoder, as Prompt decodes its reply (ADR-111 TRB-004).
func (a *legacyAgent) streamRoundTrip(ctx context.Context, cfg providerSpec, model string, body map[string]any, headers map[string]string, tio turnIO) (Response, error) {
	enableStreaming(body, tio.stream)
	jsonBody, err := marshalWire(body)
	if err != nil {
		return Response{}, fmt.Errorf("marshal request: %w", err)
	}
	url := streamURL(a.provider, cfg, tio.stream, model)
	rows := internalproviders.WireShapeTurnRebuild(cfg.ChatWireShape)
	onText := func(text string) bool { return tio.send(AgentTextDelta{Text: text}) }
	read, err := doStreamPost(ctx, a.opts.httpClient, a.provider.Name, url, jsonBody, headers, tio.stream, rows, tio.locs, onText)
	if err != nil {
		return Response{}, err
	}
	return decodeResponseRaw(a.provider.Name, cfg.ChatWireShape, read.body, a.opts.raw)
}
