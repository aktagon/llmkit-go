// Code generated — DO NOT EDIT.

package providers

// StreamDef holds provider-specific streaming configuration.
type StreamDef struct {
	Endpoint        string // alternate endpoint for streaming (empty = same as non-streaming)
	Param           string // request body field to enable streaming
	ParamValue      string // value for the stream param
	DeltaTextPath   string // JSON path to text delta in SSE event data
	DoneSignal      string // string that signals end of stream
	UsesEventTypes  bool   // whether provider uses named SSE event types
	ContentEvent    string // SSE event type for content deltas
	DoneEvent       string // SSE event type for stream end
	UsageEvent      string // SSE event type for usage data
	UsageInputPath  string
	UsageOutputPath string
	UsageOptIn      bool // BUG-028: send stream_options.include_usage to elicit a usage frame
	// FinalEvents end a successful stream with the whole response at
	// FinalBodyPath; usage and the stream locators are read in that body.
	FinalEvents   []string
	FinalBodyPath string
	// ErrorEvents end the stream in failure; RetryableErrorCodes are the
	// codes on them that make the API error retryable.
	ErrorEvents         []StreamErrorEventDef
	RetryableErrorCodes []string
}

// StreamErrorEventDef is an SSE event that ends a stream in failure, with the
// paths to its error code and message in the event's data frame.
type StreamErrorEventDef struct {
	Event       string
	CodePath    string
	MessagePath string
}

// StreamConfig returns the streaming config for a provider.
func StreamConfig(provider string) *StreamDef {
	switch ProviderName(provider) {
	case AI21:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Anthropic:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "delta.text",
			DoneSignal:      "message_stop",
			UsesEventTypes:  true,
			ContentEvent:    "content_block_delta",
			DoneEvent:       "message_stop",
			UsageEvent:      "message_delta",
			UsageInputPath:  "usage.input_tokens",
			UsageOutputPath: "usage.output_tokens",
			UsageOptIn:      false,
		}
	case Azure:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Cerebras:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Cohere:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Deepseek:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Doubao:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Ernie:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Fireworks:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Google:
		return &StreamDef{
			Endpoint:        "/v1beta/models/{model}:streamGenerateContent?alt=sse",
			Param:           "",
			ParamValue:      "",
			DeltaTextPath:   "candidates[0].content.parts[0].text",
			DoneSignal:      "",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usageMetadata.promptTokenCount",
			UsageOutputPath: "usageMetadata.candidatesTokenCount",
			UsageOptIn:      false,
		}
	case Grok:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Groq:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Jan:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Llamacpp:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Lmstudio:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Minimax:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Mistral:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Moonshot:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Ollama:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case OpenAI:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      true,
		}
	case Openrouter:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
			ErrorEvents: []StreamErrorEventDef{
				{Event: "", CodePath: "error.metadata.error_type", MessagePath: "error.message"},
			},
		}
	case Perplexity:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Qwen:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Sambanova:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Together:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Vllm:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Workersai:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Yi:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	case Zhipu:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "choices[0].delta.content",
			DoneSignal:      "[DONE]",
			UsesEventTypes:  false,
			ContentEvent:    "",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.prompt_tokens",
			UsageOutputPath: "usage.completion_tokens",
			UsageOptIn:      false,
		}
	default:
		return nil
	}
}

// WireShapeStreamConfig returns the streaming config a chat wire shape declares
// for every provider that selects it, or nil when the provider's StreamConfig
// holds (OpenAI Responses streams events, not Chat Completions chunks).
func WireShapeStreamConfig(chatWireShape string) *StreamDef {
	switch chatWireShape {
	case ChatResponsesOpenAI:
		return &StreamDef{
			Endpoint:        "",
			Param:           "stream",
			ParamValue:      "true",
			DeltaTextPath:   "delta",
			DoneSignal:      "",
			UsesEventTypes:  true,
			ContentEvent:    "response.output_text.delta",
			DoneEvent:       "",
			UsageEvent:      "",
			UsageInputPath:  "usage.input_tokens",
			UsageOutputPath: "usage.output_tokens",
			UsageOptIn:      false,
			FinalEvents:     []string{"response.completed", "response.incomplete"},
			FinalBodyPath:   "response",
			ErrorEvents: []StreamErrorEventDef{
				{Event: "error", CodePath: "code", MessagePath: "message"},
				{Event: "response.failed", CodePath: "response.error.code", MessagePath: "response.error.message"},
			},
			RetryableErrorCodes: []string{"rate_limit_exceeded", "server_error"},
		}
	default:
		return nil
	}
}

// WireShapeStreamFinishReasonPath returns the ADR-013 stream finish locator
// read with WireShapeStreamConfig; empty when the shape declares none.
func WireShapeStreamFinishReasonPath(chatWireShape string) string {
	switch chatWireShape {
	case ChatResponsesOpenAI:
		return "status"
	default:
		return ""
	}
}

// WireShapeStreamResponseIDPath returns the ADR-013 stream response-id
// locator read with WireShapeStreamConfig (ADR-099 CRF-014).
func WireShapeStreamResponseIDPath(chatWireShape string) string {
	switch chatWireShape {
	case ChatResponsesOpenAI:
		return "id"
	default:
		return ""
	}
}

// WireShapeStreamResponseModelPath returns the ADR-013 stream
// response-model locator read with WireShapeStreamConfig (ADR-099 CRF-014).
func WireShapeStreamResponseModelPath(chatWireShape string) string {
	switch chatWireShape {
	case ChatResponsesOpenAI:
		return "model"
	default:
		return ""
	}
}

// TurnRebuildMode says how a turn-rebuild row writes its source value
// (TurnRebuildMode).
type TurnRebuildMode int

const (
	RebuildSetOnce TurnRebuildMode = iota + 1
	RebuildAppendString
	RebuildFinalBody
)

// TurnRebuildRow is one row of a wire shape's stream turn-rebuild table
// (ADR-111): copy one field of a matching SSE frame into the rebuilt
// one-shot body. Frame "" reads every data frame; SlotKey "" is no slot;
// Default "" is no default.
type TurnRebuildRow struct {
	Frame   string
	SlotKey string
	Source  string
	Target  string
	Mode    TurnRebuildMode
	Default string
}

// WireShapeTurnRebuild returns the stream turn-rebuild table a chat wire
// shape declares, or nil when its streams are read by the stream locators
// alone.
func WireShapeTurnRebuild(chatWireShape string) []TurnRebuildRow {
	switch chatWireShape {
	case ChatOpenAI:
		return []TurnRebuildRow{
			{Frame: "", SlotKey: "", Source: "id", Target: "id", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "", Source: "model", Target: "model", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "", Source: "created", Target: "created", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "", Source: "choices[0].delta.role", Target: "choices[0].message.role", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "", Source: "choices[0].delta.content", Target: "choices[0].message.content", Mode: RebuildAppendString, Default: "null"},
			{Frame: "", SlotKey: "", Source: "choices[0].delta.refusal", Target: "choices[0].message.refusal", Mode: RebuildAppendString, Default: ""},
			{Frame: "", SlotKey: "", Source: "choices[0].delta.reasoning", Target: "choices[0].message.reasoning", Mode: RebuildAppendString, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].type", Target: "choices[0].message.reasoning_details[].type", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].text", Target: "choices[0].message.reasoning_details[].text", Mode: RebuildAppendString, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].summary", Target: "choices[0].message.reasoning_details[].summary", Mode: RebuildAppendString, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].data", Target: "choices[0].message.reasoning_details[].data", Mode: RebuildAppendString, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].signature", Target: "choices[0].message.reasoning_details[].signature", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].id", Target: "choices[0].message.reasoning_details[].id", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].format", Target: "choices[0].message.reasoning_details[].format", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.reasoning_details[].index", Source: "choices[0].delta.reasoning_details[].index", Target: "choices[0].message.reasoning_details[].index", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.tool_calls[].index", Source: "choices[0].delta.tool_calls[].id", Target: "choices[0].message.tool_calls[].id", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.tool_calls[].index", Source: "choices[0].delta.tool_calls[].type", Target: "choices[0].message.tool_calls[].type", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.tool_calls[].index", Source: "choices[0].delta.tool_calls[].function.name", Target: "choices[0].message.tool_calls[].function.name", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "choices[0].delta.tool_calls[].index", Source: "choices[0].delta.tool_calls[].function.arguments", Target: "choices[0].message.tool_calls[].function.arguments", Mode: RebuildAppendString, Default: ""},
			{Frame: "", SlotKey: "", Source: "choices[0].finish_reason", Target: "choices[0].finish_reason", Mode: RebuildSetOnce, Default: ""},
			{Frame: "", SlotKey: "", Source: "usage", Target: "usage", Mode: RebuildFinalBody, Default: ""},
		}
	default:
		return nil
	}
}
