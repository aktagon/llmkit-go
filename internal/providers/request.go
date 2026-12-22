// Code generated — DO NOT EDIT.

package providers

// System message placement strategies.
const (
	PlacementTopLevelField  = "TopLevelField"
	PlacementMessageInArray = "MessageInArray"
	PlacementSiblingObject  = "SiblingObject"
)

// Authentication schemes.
const (
	AuthBearerToken  = "BearerToken"
	AuthHeaderAPIKey = "HeaderAPIKey"
	AuthSigV4        = "SigV4"
)

// StructuredOutputDef holds provider-specific structured output configuration.
type StructuredOutputDef struct {
	FormatField           string
	FormatType            string
	SchemaPath            string
	BetaHeader            string
	EnforceStrict         bool
	RemoveAdditionalProps bool
	SchemaPlacement       string // "WrappedInFormat" (default) or "SiblingOfFormat"
}

// StructuredOutput returns the structured output config for a provider.
func StructuredOutput(provider string) *StructuredOutputDef {
	switch ProviderName(provider) {
	case Anthropic:
		return &StructuredOutputDef{
			FormatField:           "output_format",
			FormatType:            "json_schema",
			SchemaPath:            "schema",
			BetaHeader:            "structured-outputs-2025-11-13",
			EnforceStrict:         true,
			RemoveAdditionalProps: false,
			SchemaPlacement:       "WrappedInFormat",
		}
	case Azure:
		return &StructuredOutputDef{
			FormatField:           "response_format",
			FormatType:            "json_schema",
			SchemaPath:            "json_schema.schema",
			BetaHeader:            "",
			EnforceStrict:         true,
			RemoveAdditionalProps: false,
			SchemaPlacement:       "WrappedInFormat",
		}
	case Google:
		return &StructuredOutputDef{
			FormatField:           "generationConfig.responseMimeType",
			FormatType:            "application/json",
			SchemaPath:            "generationConfig.responseSchema",
			BetaHeader:            "",
			EnforceStrict:         false,
			RemoveAdditionalProps: true,
			SchemaPlacement:       "SiblingOfFormat",
		}
	case Grok:
		return &StructuredOutputDef{
			FormatField:           "response_format",
			FormatType:            "json_schema",
			SchemaPath:            "json_schema.schema",
			BetaHeader:            "",
			EnforceStrict:         true,
			RemoveAdditionalProps: false,
			SchemaPlacement:       "WrappedInFormat",
		}
	case Mistral:
		return &StructuredOutputDef{
			FormatField:           "response_format",
			FormatType:            "json_schema",
			SchemaPath:            "json_schema.schema",
			BetaHeader:            "",
			EnforceStrict:         true,
			RemoveAdditionalProps: false,
			SchemaPlacement:       "WrappedInFormat",
		}
	case OpenAI:
		return &StructuredOutputDef{
			FormatField:           "response_format",
			FormatType:            "json_schema",
			SchemaPath:            "json_schema.schema",
			BetaHeader:            "",
			EnforceStrict:         true,
			RemoveAdditionalProps: false,
			SchemaPlacement:       "WrappedInFormat",
		}
	default:
		return nil
	}
}

// ToolCallDef holds provider-specific tool call configuration.
type ToolCallDef struct {
	ArgsFormat          string // "map" or "json_string"
	ResultRole          string
	ResultErrorEncoding string // how a failed tool result is marked (ADR-088 STEP-014): "is_error_flag", "error_response_key", "status_field", or "" for no error field
	IDSource            string // "id_field" or "function_name"
	ParamsWireField     string // JSON key for tool params (ADR-025); "parameters" default
}

// ToolCallConfig returns the tool call config for a provider.
func ToolCallConfig(provider string) *ToolCallDef {
	switch ProviderName(provider) {
	case AI21:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Anthropic:
		return &ToolCallDef{
			ArgsFormat:          "map",
			ResultRole:          "user",
			ResultErrorEncoding: "is_error_flag",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Azure:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Bedrock:
		return &ToolCallDef{
			ArgsFormat:          "map",
			ResultRole:          "user",
			ResultErrorEncoding: "status_field",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Cerebras:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Cohere:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Deepseek:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Doubao:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Ernie:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Fireworks:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Google:
		return &ToolCallDef{
			ArgsFormat:          "map",
			ResultRole:          "user",
			ResultErrorEncoding: "error_response_key",
			IDSource:            "function_name",
			ParamsWireField:     "parametersJsonSchema",
		}
	case Grok:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Groq:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Jan:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Llamacpp:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Lmstudio:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Minimax:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Mistral:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Moonshot:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Ollama:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case OpenAI:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Openrouter:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Qwen:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Sambanova:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Together:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Vllm:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	case Zhipu:
		return &ToolCallDef{
			ArgsFormat:          "json_string",
			ResultRole:          "tool",
			ResultErrorEncoding: "",
			IDSource:            "id_field",
			ParamsWireField:     "parameters",
		}
	default:
		return nil
	}
}

// FileUploadDef holds provider-specific file upload configuration.
type FileUploadDef struct {
	Endpoint         string
	FieldName        string
	ExtraFields      string // JSON object of extra form fields
	BetaHeader       string
	ResponseIdPath   string
	ResponseUriPath  string
	ResponseNamePath string
	ResponseMimePath string
	RefType          string // content block type for file references
	RefIdField       string // dotted path to file ID in reference block
	RefUriField      string // dotted path to file URI in reference block
	RefMimeField     string // dotted path to MIME type in reference block
	RefExtraFields   string // JSON of static sibling fields for file reference
}

// FileUploadConfig returns the file upload config for a provider.
func FileUploadConfig(provider string) *FileUploadDef {
	switch ProviderName(provider) {
	case Anthropic:
		return &FileUploadDef{
			Endpoint:         "/v1/files",
			FieldName:        "file",
			ExtraFields:      ``,
			BetaHeader:       "",
			ResponseIdPath:   "id",
			ResponseUriPath:  "",
			ResponseNamePath: "filename",
			ResponseMimePath: "mime_type",
			RefType:          "document",
			RefIdField:       "source.file_id",
			RefUriField:      "",
			RefMimeField:     "",
			RefExtraFields:   `{"source":{"type":"file"}}`,
		}
	case Google:
		return &FileUploadDef{
			Endpoint:         "/upload/v1beta/files",
			FieldName:        "file",
			ExtraFields:      ``,
			BetaHeader:       "",
			ResponseIdPath:   "file.name",
			ResponseUriPath:  "file.uri",
			ResponseNamePath: "file.displayName",
			ResponseMimePath: "file.mimeType",
			RefType:          "fileData",
			RefIdField:       "",
			RefUriField:      "fileData.fileUri",
			RefMimeField:     "fileData.mimeType",
			RefExtraFields:   ``,
		}
	case Grok:
		return &FileUploadDef{
			Endpoint:         "/v1/files",
			FieldName:        "file",
			ExtraFields:      `{"purpose":"assistants"}`,
			BetaHeader:       "",
			ResponseIdPath:   "id",
			ResponseUriPath:  "",
			ResponseNamePath: "filename",
			ResponseMimePath: "",
			RefType:          "",
			RefIdField:       "",
			RefUriField:      "",
			RefMimeField:     "",
			RefExtraFields:   ``,
		}
	case OpenAI:
		return &FileUploadDef{
			Endpoint:         "/v1/files",
			FieldName:        "file",
			ExtraFields:      `{"purpose":"assistants"}`,
			BetaHeader:       "",
			ResponseIdPath:   "id",
			ResponseUriPath:  "",
			ResponseNamePath: "filename",
			ResponseMimePath: "",
			RefType:          "file",
			RefIdField:       "file.file_id",
			RefUriField:      "",
			RefMimeField:     "",
			RefExtraFields:   ``,
		}
	default:
		return nil
	}
}
