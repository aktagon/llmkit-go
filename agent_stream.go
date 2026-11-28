package llmkit

import (
	"context"
	"errors"
	"fmt"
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

// errAgentStreamStopped ends a call whose caller stopped reading its events.
var errAgentStreamStopped = fmt.Errorf("agent stream stopped by the caller: %w", context.Canceled)

// streamRoundTrip is filled in with the stream reader.
func (a *legacyAgent) streamRoundTrip(ctx context.Context, cfg providerSpec, model string, body map[string]any, headers map[string]string, tio turnIO) (Response, error) {
	return Response{}, errors.New("not yet")
}
