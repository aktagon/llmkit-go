# Changelog

All notable changes to the Go SDK are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [5.1.0] — 2026-12-27

### Added

- **`APIError.Step` names the request that failed.** A video, transcription
  or batch job and a file upload can send more than one kind of request. A
  video `Wait`, for example, sends a status check, then for some providers a
  file lookup, a download and a delete. An `*APIError` from such a call now
  says which request the provider rejected. `Step` is a `CallStep`:
  `StepSubmit`, `StepUpload`, `StepPoll`, `StepFileRetrieve`, `StepDownload`,
  `StepDelete` or `StepCancel`. No call of the Go SDK sends a cancel request
  today.
  A failed delete arrives as a `*VideoDeleteError`, which holds the video;
  `errors.As` finds the `*APIError` with `StepDelete` inside it.

  ```go
  var apiErr *llmkit.APIError
  if errors.As(err, &apiErr) && apiErr.StatusCode == 404 {
      switch apiErr.Step {
      case llmkit.StepPoll:     // the job is gone
      case llmkit.StepDownload: // check the status again
      default:                  // a step this code does not know
      }
  }
  ```

  - `Step` is empty for every other call, such as a chat prompt, an image or a
    synchronous transcription.
  - One request of a batch submit carries no step: the request that creates
    a prompt cache before the batch is sent.
  - Only an `*APIError` has a step. A network error and a timeout name none.
  - A later minor version may add values, so a `switch` needs a `default`
    case. The steps one call can return may change too: a provider can gain or
    lose a request.
  - `Error()` prints what it printed before, and every error keeps its type
    and its wrapping.
  - Two things you can observe change. `%#v` and `%+v` of an `APIError` print
    the new field. Two `APIError` values that differ only in `Step` are not
    equal under `==`, so a test that compares an SDK error from one of these
    calls with an `APIError` it built itself must set `Step`.

## [5.0.0] — 2026-12-27

### Added

- **`APIError.Body` and `APIError.Reason`.** `Body` is the provider's reply
  body as received. `Error()` does not print it, because a reply body can
  repeat parts of the request. `Reason` is the provider's error reason, for
  example Google's `API_KEY_INVALID`; `Type` still holds the error type.
- **`APIError.RetryAfter` reads more forms.** The wait comes from
  `retry-after-ms` first, then from `retry-after` in seconds, which may have a
  fraction, or as an HTTP date. Before, only whole seconds were read.
- **`ToolResult.IsError`.** The field is true when the tool failed or the
  model called a tool that is not registered. The Agent sets it. It is on the
  tool turn in `Messages()`, on the `AgentToolResult` stream event and in a
  saved history. `Save` writes `is_error` only when it is true, and `Load`
  reads a history without the key as false, so a history saved by an earlier
  version still loads. A `ToolResult` you build yourself is sent as you built
  it: the SDK adds no `error: ` prefix and does not compare the flag with the
  text.

### Changed

- **BREAKING — the module path is now `github.com/aktagon/llmkit-go/v5`.**
  Change every import and run `go get`, then `go mod tidy`. No other source
  change is needed for the path.

  ```go
  // Before
  import "github.com/aktagon/llmkit-go/v4"
  // After
  import "github.com/aktagon/llmkit-go/v5"
  ```

  ```sh
  go get github.com/aktagon/llmkit-go/v5
  ```
- **BREAKING — a failed tool is marked as failed in the request.** When a
  tool returns an error, or the model calls a tool that is not registered, the
  next request tells the provider that the tool failed, where the provider has
  a field for it. The result text still starts with `error: `.
  - Anthropic: the `tool_result` block carries `"is_error": true`.
  - Google: the function response is `{"error": <text>}`; before, it was
    `{"result": <text>}`.
  - Bedrock: the `toolResult` carries `"status": "error"`. AWS documents this
    field for Amazon Nova and Anthropic Claude 3 and 4 models only.
  - OpenAI, Grok, Deepseek and the other Chat Completions providers have no
    such field. Their requests do not change.
  - A request after a successful tool is the same as before.
- **BREAKING — a tool that is not registered fires both `tool_call`
  middleware events.** Before, it fired none. The post event has `Err` set to
  `unknown tool "<name>"` and `ErrType` set to `error`, so middleware and
  telemetry record a failure. The result text is
  `error: unknown tool "<name>"` with the name as the model wrote it; before,
  a name with a quote or a backslash was escaped.
- **BREAKING — a cancelled context ends the run when a tool returns.** When
  the context passed to `Prompt` or `Stream` is done by the time a tool
  returns, the call returns `ctx.Err()`. The tool's result is not recorded and
  not sent to the model, and the `tool_call` post event carries `ctx.Err()`.
  Before, the result was recorded and the next request failed with a
  transport error that wrapped the cancellation. A tool still receives no
  context, so a slow tool runs to its end first. A panic in a tool is not
  recovered, as before.
- **BREAKING — `APIError.RetryAfter` is `*time.Duration`.** It is `nil` when
  the reply named no wait. A wait of zero now means the provider said to retry
  now; before, zero also meant "no wait named".

  Before:

  ```go
  var apiErr *llmkit.APIError
  if errors.As(err, &apiErr) && apiErr.Retryable {
      wait := 2 * time.Second
      if apiErr.RetryAfter > 0 {
          wait = apiErr.RetryAfter
      }
      time.Sleep(wait)
  }
  ```

  After:

  ```go
  var apiErr *llmkit.APIError
  if errors.As(err, &apiErr) && apiErr.Retryable {
      wait := 2 * time.Second
      if apiErr.RetryAfter != nil {
          wait = *apiErr.RetryAfter
      }
      time.Sleep(wait)
  }
  ```

- **BREAKING — `APIError.Retryable` follows the provider's own answer.** When
  an Anthropic reply carries `x-should-retry: true` or `x-should-retry: false`,
  `Retryable` is that value. A 429 that will keep failing, such as a spend
  limit, is then reported as not retryable. Without the header, and for every
  other provider, `Retryable` is still true for status 429 and for 500 and
  above. No source change is needed.
- **BREAKING — every call type reports the same `APIError`.** An error reply
  on a video, batch or transcription call now carries `Provider`, the
  provider's message text in `Message` and its error type in `Type`. Before,
  `Provider` was empty and `Message` was the whole reply body; read `Body` for
  that. The text of `Error()` changes with it, for example from
  `: {"error":{"message":"Unsupported request"}} (400)` to
  `openrouter: Unsupported request (400)`.
- **BREAKING — `APIError.Message` is `HTTP <status>` when the reply has no
  readable message.** Examples are `HTTP 502` and `HTTP 404`. This covers a
  body that is not JSON, an empty body, and a JSON body whose message is
  absent, `null`, an object or an array. Before, `Message` was the whole reply
  body, and `Error()` printed it; an object printed as `map[...]`. `Type` and
  `Reason` are now empty when the reply holds an object or an array there.
  The reply body is in `Body`, unchanged.

  ```go
  // Before: Message held the gateway's HTML page.
  if strings.Contains(apiErr.Message, "Bad Gateway") { /* ... */ }

  // After: Message is "HTTP 502". Read the status, or Body for the page.
  if apiErr.StatusCode == http.StatusBadGateway { /* ... */ }
  ```
- **BREAKING — every status outside 200-299 is an error reply.** A reply with
  a status from 300 to 399 now returns an `*APIError` with that status, for
  example `openai: HTTP 302 (302)` for a 302 that names no `Location`. Before, only 400 and above did, and such a
  reply was parsed as a success. The HTTP client still follows a redirect that
  names a `Location`, as before. No source change is needed.
- **A failed model list or model lookup carries the `APIError`.**
  `errors.Is(err, llmkit.ErrModelsUnavailable)` and
  `errors.Is(err, llmkit.ErrModelsScope)` still match, and
  `errors.As(err, &apiErr)` now reads the provider's message, body and retry
  fields. The error text ends with the provider's message in place of
  `(status 429)`.
- **A saved history with a `null` in a tool result is refused.** `LoadHistory`
  and `Agent.Load` return `ErrMalformedWire` when `is_error`, `content` or
  `tool_use_id` of a tool result is `null`. Before, `null` was read as `false`
  or as an empty string. A value of another wrong type was refused before and
  still is. A history without the `is_error` key still loads.

### Removed

- **BREAKING — the three per-call HTTP client options are removed.**
  `WithHTTPClient`, `WithVideoHTTPClient` and `WithTranscriptionHTTPClient`
  no longer exist. Set the client once with `Client.HTTPClient`; every
  request of the client and every handle it returns then uses it. For a
  handle rebuilt from a saved job id, set `Provider.HTTPClient`.

  Before:

  ```go
  h, err := client.Video.Model(model).Submit(ctx, prompt)
  resp, err := h.Wait(ctx, llmkit.WithVideoHTTPClient(c))
  ```

  After:

  ```go
  client = client.HTTPClient(c)
  h, err := client.Video.Model(model).Submit(ctx, prompt)
  resp, err := h.Wait(ctx)
  ```

  `batchHandle.Wait(ctx, llmkit.WithHTTPClient(c))` and
  `transcriptionHandle.Wait(ctx, llmkit.WithTranscriptionHTTPClient(c))`
  change the same way.

- **BREAKING — `Wait` and `Poll` on a transcription or video handle take no
  options.** `TranscriptionHandle.Wait`, `TranscriptionHandle.Poll` and
  `VideoHandle.Wait` took `...TranscriptionOption` or `...VideoOption` and did
  nothing with them: the middleware those options carry fires on `Submit` and
  `Transcribe` only. Remove the argument. `BatchHandle.Wait` and `Poll` still
  take their poll options.

  Before:

  ```go
  resp, err := h.Wait(ctx, llmkit.WithVideoMiddleware(logCalls))
  status, err := th.Poll(ctx, llmkit.WithTranscriptionMiddleware(logCalls))
  ```

  After:

  ```go
  resp, err := h.Wait(ctx)
  status, err := th.Poll(ctx)
  ```

### Fixed

- **A model listing stops when the provider repeats a page marker.** When a
  reply names a page marker that this listing already sent,
  `Models.Provider(p).List` returns `ErrModelsUnavailable`
  with the marker in the message, and no models. Before, the listing asked
  for the same pages without end.

### Security

- **BREAKING — the default HTTP client refuses a redirect to another
  origin.** When you set no client with `HTTPClient`, the SDK follows a
  redirect only when the target has the same scheme, host and port as the
  request that was redirected. A redirect to any other origin ends the call
  with an error that names the redirect status and the target's scheme and
  host. Before, the redirect was followed. Go removes `Authorization` and
  cookies when a redirect changes the host, and keeps every other header, so
  a key in `x-api-key` or `x-goog-api-key` reached the other host. A base URL
  that redirects to another host, for example from `http` to `https`, now
  fails: set the final address as the base URL. To get the old behaviour,
  supply your own client, for example `.HTTPClient(&http.Client{})`. A client
  you supply keeps its own `CheckRedirect`. `http.DefaultClient` is not
  modified. A video download follows a redirect to another host and sends
  no key or custom header there.

## [4.4.1] — 2026-12-22

### Fixed

- **Release binaries and the Homebrew formula are available again.** Version
  4.4.0 was published as a Go module only: its release build failed, so it
  has no release binaries and Homebrew still installs 4.3.0. The code of
  4.4.1 is the same as 4.4.0. A project that uses the module needs no change.

## [4.4.0] — 2026-12-22

### Added

- **Your own HTTP client.** `Client.HTTPClient(c)` takes a `*http.Client` and
  sends every provider request of the client through it: text, stream, agent,
  batch, cache create, image, music, speech, transcription, video, upload and
  the model list. A batch, video or transcription handle the client returns
  polls through it as well. Use it for a proxy, a custom certificate
  authority, mutual TLS or request tracing:
  `llmkit.Google(key).HTTPClient(&http.Client{Transport: proxyTransport})`.
  - `Client.Timeout` still applies, and the SDK does not modify your client.
    A `Timeout` set on your own client applies too; the shorter one wins.
  - Your client applies its own redirect policy, including which headers it
    sends to the new host.
  - `HTTPClient(nil)` restores the default client.
  - A per-call option (`WithHTTPClient`, `WithVideoHTTPClient`,
    `WithTranscriptionHTTPClient`) wins over the client-level setting.
- **`Provider.HTTPClient`.** The field holds the client for a `Provider` built
  by hand. A handle rebuilt from a saved job id uses the default client unless
  you set this field; an HTTP client cannot be saved with the handle.

### Security

- **The video download no longer sends the API key to another host.** A
  finished video job names the address to download the video from. The SDK
  sent the provider's auth headers to that address without checking it. It now
  sends them only when the address has the same scheme, host and port as the
  status request it just made. It fetches any other address with no headers,
  so your own `Headers` are not sent there either. Only OpenRouter video uses
  this download, and its address is on its own host. No API changed.

## [4.3.0] — 2026-12-21

### Added

- **Three image models.** `gemini-nano-banana-3` on Google, and
  `gpt-image-2.6-sunburst` and `gpt-image-2.6-flare` on OpenAI, are in the
  image model list. `gemini-nano-banana-3` is also in the model catalogue.
- **The `8K` image size.** `8K` is in the list of image sizes of
  `gemini-nano-banana-3`, beside `1K`, `2K` and `4K`. Set it with
  `ImageSize("8K")`.
- **Image background on Google.** `Image.Background(s)` now works with Google:
  the value goes out as `imageConfig.background`. Before, the SDK refused it for Google with
  a validation error. The value is the provider's own spelling:
  Google takes `TRANSPARENT`, `OPAQUE` or `AUTO`, and OpenAI takes
  `transparent`, `opaque` or `auto`. Google documents the setting for
  `gemini-nano-banana-3`, where `TRANSPARENT` returns a PNG with an alpha
  channel.

### Fixed

- **A base URL that ends in `/` no longer produces `//` in the request path.**
  A client configured with `https://gateway.example/proxy/` sent requests to
  `/proxy//v1/...`. Every request now joins the base URL and the path with
  one slash.
- **`APIError.RetryAfter` is set on every call.** Only a streamed call read
  the reply's `Retry-After` header. A text prompt, agent turn, cache create,
  image, upload, music, speech, video submit and batch call always reported 0.
  They now report the header's wait.
- **A 429 or 5xx reply to a poll, a result or video download, a batch file
  upload or a delete is `Retryable`.** These reported `Retryable` false for
  every status. A retry loop on `Retryable` now retries them.

### Security

- **The Google API key no longer travels in the URL.** Every request to
  Google now sends the key in the `x-goog-api-key` header. Before, the key was
  the `?key=` query parameter, which proxies, load balancers and request logs
  record. No API changed. A proxy or test server that read the key from
  `?key=` must read the header.

## [4.2.0] — 2026-11-29

This version was not published. Its changes ship in 4.3.0.

### Added

- **`Agent.Stream`.** `bot.Stream(ctx, msg)` runs the same tool loop as
  `bot.Prompt(ctx, msg)` and streams each turn. It returns an `*AgentStream`.
  Range over `Events()` to receive `AgentEvent` values: `AgentTextDelta` as
  each piece of text arrives, `AgentToolCall` once the turn is complete and
  before the tool runs, `AgentToolResult` after the tool ran, and
  `AgentTurnEnd` with that turn's usage. After the loop, `Response()` returns
  the same Response `Prompt` would return, with usage summed over the turns,
  and `Err()` returns any error that ended the call. To stop, `break` out of
  the range loop. A tool runs only after you have taken its `AgentToolCall`,
  so a `break` at that event means the tool never runs. The call's turns join
  the history before the last `AgentTurnEnd` reaches you, so a `break` there
  leaves the call saved. An error or an earlier `break` leaves the history
  unchanged and keeps the call's complete turns in `UnsavedTurns`. Middleware sees the
  same events as for `Prompt`. It works on Chat Completions providers; on
  another API shape it fails with a `*ValidationError` that names the shape.
- **`StreamError`.** A stream that cannot be read to a complete turn returns a
  `*StreamError` with a `Kind`: `StreamTooLarge` (`"too_large"`),
  `StreamIncomplete` (`"incomplete"`) or `StreamMalformed` (`"malformed"`).

### Fixed

- **`UnsavedTurns` holds only complete turns.** A model turn is complete when
  every tool call in it has a result. After an error, a middleware veto or a
  stopped stream, in `Prompt` and in `Stream`, a last model turn that is not
  complete is dropped together with the results it already has. The unsaved
  turns are therefore always valid to send back, and a retry asks the model
  again. Tools that already ran are not undone, so a retry runs them again.
- **Every `Stream` call clears `UnsavedTurns`** of the call before, including
  a `Stream` that fails at once on an unsupported API shape.

### Changed

These change the behaviour of `Text.Stream`.

- **Chat Completions streams report the whole response.** `Response()` now
  carries every usage dimension the provider reports (cache, reasoning and
  cost as well as input and output), the response's `Created` time, and the
  finish reason, as `Prompt` does.
- **A Chat Completions stream must end with `[DONE]`.** A stream that ends
  without `data: [DONE]`, or without the blank line after it, now fails with
  a `*StreamError` of kind `StreamIncomplete`. It succeeded before. Every live
  provider we tested ends its streams this way. The same holds for a stream
  whose provider ends it with a done event, such as Anthropic's
  `message_stop`.
- **Server-sent events are read to the specification.** A `data:` field
  without a space after the colon, CR line ends and a leading byte order mark
  are now read. An event with no blank line after it at the end of the stream
  is discarded. Invalid UTF-8 becomes U+FFFD.
- **16 MiB limits.** A stream that sends more than 16 MiB without completing an
  event, or whose rebuilt turn passes 16 MiB, fails with a `*StreamError` of
  kind `StreamTooLarge`. The old limit was 10 MiB per line.
- **OpenRouter mid-stream errors.** An OpenRouter stream that reports an error
  in a data frame now fails with an `*APIError` of status 200 and the
  provider's message.

## [4.1.2] — 2026-11-26

### Fixed

- **Image type on chat requests.** A chat image you pass with an empty MIME
  type is now typed from its first bytes: PNG, JPEG, GIF, WebP, AVIF, HEIC or
  SVG. It was sent with an empty type before. A type you state is always sent
  unchanged. This covers text, stream, agent and batch requests.

### Changed

- **New validation error for a chat image with no type.** A chat request now
  fails before it is sent when an image has an empty MIME type and its bytes
  match none of the formats above. The error names the image, for example
  `messages[0].parts[1]`. Set the image's MIME type to send it.
- **Batch errors name the request.** A validation error about a request's
  messages now starts with the request's position in the batch, for example
  `requests[2].messages[0].parts[1]`. It was `messages[0].parts[1]` before.
  One such request stops the whole batch before anything is sent, as before.

## [4.1.1] — 2026-11-26

### Fixed

- **Image type on OpenRouter results.** An OpenRouter image is now labelled
  with the type the reply names, for example `image/jpeg`. It was always
  labelled `image/png`.
- **Image type when the reply names none.** The type now comes from the
  image's first bytes: PNG, JPEG, GIF, WebP, AVIF, HEIC or SVG. An image that
  matches none is labelled `application/octet-stream`. It was labelled
  `image/png` before.
- **Image type on requests.** An image you pass with an empty MIME type is now
  typed from its first bytes, by the same formats. This covers image parts,
  the mask, the first and last frame of a video and reference images. It was
  sent as `image/png` before. A type you state is always sent unchanged.
- **File names in OpenAI image edits** now carry the extension of the image's
  type. A GIF, SVG, AVIF or HEIC file was named `.bin` before.

### Changed

- **New validation error for an image with no type.** A request now fails
  before it is sent when an image has an empty MIME type and its bytes match
  none of the formats above. The error names the image (`parts[0]`, `mask`,
  `last_frame` or `reference_images[0]`). Set the image's MIME type to send
  it. Such an image was sent as `image/png` before.

## [4.1.0] — 2026-11-25

### Added

- **Cost on image and video results.** `usage.cost` now holds the
  provider-reported charge in USD for OpenRouter and xAI image generation and
  for a finished OpenRouter or xAI video. It was always absent before. Other
  providers report no cost, and the field stays absent for them.
- **OpenRouter image model `google/gemini-nano-banana-2.1`**, with image input
  (up to 14 reference images).
- **OpenRouter video model `google/gemini-omni-1.2-flash`**: text to video and
  image to video with first and last frames, 3 to 15 seconds, 360p to 4K, 16:9
  and 9:16. A test call from the EU on 2026-11-16 failed with "Video generation
  failed"; calls from other regions have not been tested.
- **Reference images on OpenRouter video.** `AddReferenceImage` now works on
  OpenRouter; the image is sent inline. `bytedance/seedance-2.5` is listed as
  taking reference images. On other OpenRouter video models the request is
  sent, and OpenRouter answers if the model cannot use them.
- **Reference images by HTTPS URL:** `(*Video).AddReferenceImageURL(url)`. OpenRouter fetches the image
  from the URL; the SDK does not download it. Every other video provider
  rejects a URL reference before sending the request.

### Changed

- **Reference images no longer force an 8-second video.** A set duration is
  sent as is; with no duration, Vertex Veo still asks for 8 seconds.
- **The reference-image limit is per model.** Vertex Veo models still take at
  most 3. Models with no stated limit are no longer capped at 3. The error
  message now names the model.
- **Reference images with a first or last frame** are still rejected before
  send on Vertex Veo, but the error is different: `ValidationError.Field` is now
  `parts` instead of `reference_images`, and the message names the inputs
  Vertex has no request for. OpenRouter rejects the same mix the same way.
- **OpenRouter video models other than `bytedance/seedance-2.5`** and
  `google/gemini-omni-1.2-flash` now report `VideoHints.ReferenceImages` as unknown
  (`SupportUnknown`) instead of `SupportNo`: no source states it for them.

## [4.0.0] — 2026-11-15

### Added

- **`Video.Resume(id)` returns the handle for a job submitted in another
  process**, built from your own client: its key, base URL, headers and
  timeout, the builder's model, and its `Raw` and `KeepStored` choices. Use it
  instead of building a `Provider` by hand, which drops the client's headers,
  base URL and timeout.
- **`Video.Audio(on bool)` turns a video's audio track on or off.** OpenRouter
  sends it as `generate_audio` and Vertex Veo as `parameters.generateAudio`.
  Without the call no field is sent, and the provider default applies. On other
  video providers it is rejected before send.

### Changed

- **BREAKING — the module path is now `github.com/aktagon/llmkit-go/v4`.**
  Replace `github.com/aktagon/llmkit-go/v3` with
  `github.com/aktagon/llmkit-go/v4` in every import and in `go get`, then run
  `go mod tidy`. No other source change is needed for the path.
- **BREAKING — `Text.Schema` is rejected before send when the provider cannot
  carry a schema, or when the schema is not valid JSON.** The call fails with
  `*ValidationError` on field `schema` and sends nothing. Before, the schema
  was dropped and the call returned free text. Providers that take a schema:
  anthropic, azure, google, grok, mistral and openai.
- **The `google` default model is now `gemini-3.5-flash-lite`.** It replaces
  `gemini-2.5-flash`, which Google shuts down on 2026-12-01, at the same price.
  A call that names `gemini-2.5-flash` still sends it.

## [3.3.0] — 2026-11-07

### Added

- **`gemini-3-pro-image` on `google`.** The known models now list the stable
  Nano Banana Pro id, so calls to it are no longer flagged as unlisted.
- **`gemini-omni-1.2-flash` on `google`.** The known models now list it beside
  `gemini-omni-1.1-flash`, which Google routes to 1.2 from 2026-12-03.
- **`gemini-3.5-flash-lite` and `gemini-3.8-flash` on `google`.** The known models
  now list both, ahead of the `gemini-2.5-flash` and `gemini-2.5-pro` shutdown on
  2026-12-01.

### Changed

- A duration on Gemini Omni video is still rejected before send. The error now
  reads "llmkit sends no duration for Gemini Omni video".

## [3.2.0] — 2026-11-04

### Added

- **`PreviewRequest(text)` on `Image`, `Music`, `Speech` and `Video`
  returns the request body the builder would send, without sending it.** It
  needs no network and no real key: any non-empty key works. It runs the same
  checks as `Generate` or `Submit`, so an invalid request fails the same way,
  and it calls no middleware. It returns the body bytes only, never the URL
  or headers, which can carry the key. OpenAI image edits send a multipart
  body, so they return a `ValidationError` on field `preview`. Example:
  `body, err := c.Image.Model("gemini-2.5-flash-image").AspectRatio("16:9").PreviewRequest("a red fox")`.

- **`ThinkingType(mode)` on `Text` and `Agent`, and `Request.ThinkingType`,
  set Anthropic's `thinking.type`.** The modes are `adaptive`, `enabled`,
  `disabled` and `between_tools`; any other value fails before send. When
  set, it wins over the type that `ReasoningEffort` or `ThinkingBudget`
  sends. A Sonnet 5.5 caller turns thinking off with
  `c.Text.Model("claude-sonnet-5-5").ReasoningEffort("low").ThinkingType("between_tools")`.

## [3.1.0] — 2026-11-02

### Added

- **`llmkit.KnownModels(name)` lists the models this SDK version states
  facts for, with no client, no API key and no network.** It returns a
  `[]ModelInfo` sorted by ID, with `Capabilities`, the hints and the model's
  label as `DisplayName`. The live fields (`Description`, `ContextWindow`,
  `Raw` and the rest) are empty. A provider with no listed models returns
  an empty list. The list is not proof that the provider serves a model;
  use `c.Models.Provider(p).List(ctx)` for that.
- **`ModelInfo.Music` holds a `*MusicHints`** for a model the SDK lists for
  music generation: whether it takes lyrics, the maximum duration in
  seconds, the audio formats it can return, and whether it takes image
  parts. `Lyrics` is `SupportUnknown` when no source states it;
  `ImageInput` is always `SupportYes` or `SupportNo`.
- **`SpeechHints.MaxSpeakers`** is the number of speakers the model takes,
  or 0 when no source states it. **`SpeechHints.Rejects`** names the
  request options the SDK rejects before send for the model, from
  `"speakers"` and `"style"`, sorted.
- **`Capability` gains `CapSpeechGeneration`, `CapMusicGeneration`,
  `CapVideoGeneration` and `CapTranscription`.** A model in a provider's
  image, speech, music or video model list carries that capability in
  `ModelInfo.Capabilities`, from both `KnownModels` and the live list, so
  `c.Models.WithCapability(llmkit.CapSpeechGeneration)` finds speech
  models. `Client.Supports` answers the four from the provider's
  configuration. `Capability` and its constants are now declared in the
  `providers` package; `llmkit.Capability` and the `llmkit.Cap*` names
  stay as aliases.
- **`providers.ProviderInfo.Capabilities`** lists what a provider offers,
  with no client and no API key, in the order the `Cap*` constants are
  declared. `CapCatalogue` is not listed.
- `KnownModels` lists chat models only for providers with compiled chat
  facts (today Anthropic, Google and OpenAI).
- `ModelInfo.DisplayName` falls back to the model's label when the
  provider's model list carries no name.

### Changed

- A model's capabilities are listed in the order the `Cap*` constants are
  declared.
- **`json.Marshal(ModelInfo)` now writes a different JSON form.**
  `ModelInfo` gains a `MarshalJSON` method that writes the form the Go,
  TypeScript and Rust SDKs share: camelCase keys, `provider` as the provider
  name, and `null` for an absent or unknown value. Before, `json.Marshal`
  wrote the Go field names and the whole `Provider` value, API key
  included. Code that parses the old output must read the new keys.

## [3.0.0] — 2026-11-02

### Added

- **`ModelInfo` carries what the SDK's catalogue states about a model.**
  `ModelInfo.Image`, `Video` and `Speech` are filled for a model the SDK
  lists for that capability, and nil otherwise. `ImageHints` holds the aspect
  ratios, sizes and whether the model takes image parts. `VideoHints` holds
  the resolutions, aspect ratios, maximum duration in seconds, and whether
  the model takes a seed image, a last frame or reference images.
  `SpeechHints` holds whether the model takes a speech style. Each support
  fact is a `providers.Support`: `SupportUnknown` when no source states it.
  The values are hints: a request outside them is still sent.
- **`providers.Event.ModelUnlisted` marks a model the SDK does not list.**
  Image, speech, music, video, chat, stream, agent and batch set it on their
  pre and post middleware events. It is true when the SDK's model list does
  not hold the model for that provider, so no per-model check ran before the
  request was sent. It is not a telemetry attribute.
- **`ImageHints.MaxInputImages` and `VideoHints.MaxInputImages` report the
  input-image limit.** Each is the most input images the catalogue lists for
  the model, and 0 when no source states a limit. `grok-imagine-video`
  reports 1. Read it from the model's hints:
  `p := llmkit.Provider{Name: "openai", APIKey: key}`, then
  `info, err := c.Models.Provider(p).Get(ctx, "gpt-image-1")`, then
  `info.Image.MaxInputImages` when `info.Image` is not nil.
- **Package `llmkit` names the types a caller reaches.** `llmkit.Event`,
  `MiddlewarePhase` (`PhasePre`, `PhasePost`), `MiddlewareOp` (every `Op*`
  constant), `Support` (`SupportUnknown`, `SupportYes`, `SupportNo`) and
  `ProviderInfo` alias the `providers` types, beside the existing `Usage`,
  `MiddlewareFn`, `FinishReason` and `JobFailureCode` aliases. Each constant
  is listed under its type in `go doc`. Code that names `providers.Event`
  keeps compiling.
- **Video on `google` through Gemini Omni.** `gemini-omni-1.1-flash` makes a
  video from a text prompt on the Gemini Interactions API. It sends
  `.Resolution(r)` and `.AspectRatio(r)`. The SDK rejects a duration, a seed
  image, a last frame or reference images before send. The video bytes arrive
  in the reply. `VideoResponse.Usage` reports input, output and reasoning
  tokens.
- **`VideoHandle.Wait` deletes the job that Gemini Omni stores.** Once Wait
  has the video, it sends a DELETE for the stored job.
  `c.Video.KeepStored()` keeps the job. The handle records the choice in
  `VideoHandle.KeepStored`, so a resumed Wait applies it. When the delete
  fails, Wait returns the video and a `*VideoDeleteError`. The error holds
  the job `ID`, the same `Video` and the delete error in `Err`. Gemini Omni
  is the only provider that stores jobs, so Wait on other providers is
  unchanged.
- **`Video.Duration(s)`, `Resolution(r)` and `AspectRatio(r)` set the video
  length, resolution and aspect ratio.** OpenRouter, Grok and Vertex Veo send
  all three. Gemini Omni sends resolution and aspect ratio. Any other
  provider rejects a set option with a `*ValidationError` before send. A
  value outside the model's hints is still sent.
- **`Video.LastFrame(mime, data)` and `Video.AddReferenceImage(mime, data)`.**
  `LastFrame` sets the frame the video ends on. Send it with a first frame
  from `.Image(...)`; Vertex Veo and OpenRouter send it.
  `AddReferenceImage` adds an image of a person, character or product the
  video keeps. Vertex Veo takes up to 3, without a first or last frame, and
  only an 8-second duration. A provider whose request has no field for the
  input rejects it before send.
- **Multi-speaker speech and a speech style.** `Speech.AddSpeaker(name,
  voice)` declares a speaker, and `AddLine(speaker, text)` adds a line it
  says. Declare exactly 2 speakers, and pass empty text to `Generate`.
  Google takes multi-speaker requests. `AddStyledLine(speaker, style, text)`
  gives one line a delivery style, such as "calm and relaxed".
  `Style(s)` sets the style of a single-voice request. OpenAI and Google send
  a style; any other provider rejects it before send.
- **New provider capabilities.** Speech generation runs on `google` (Gemini
  TTS), `grok`, `minimax` and `openrouter`. Image and video generation run on
  `openrouter`.
- **`ProviderTurn` keeps the assistant turn as the provider wrote it.**
  `Response.ProviderTurn` and `Message.ProviderTurn` hold its JSON text in
  `Wire` and its format in `WireShape`. The Agent, and a loop that passes
  the message on, send the turn back unchanged on the next request.
  `SaveHistory` and `LoadHistory` keep it. A turn you write yourself has
  none, and the SDK builds it from the parts. Bedrock replies carry none.

- **`Response.Created` (`*int`).** The Unix time the provider reports, read
  from `created` (Chat Completions) or `created_at` (Responses); nil when the
  provider reports none.
- **`Response.ToolCalls()`.** `Text.Request` sends `req.Tools` and returns
  the model's tool calls without running them. Read them with
  `resp.ToolCalls()`.
- **BREAKING — `FinishReason` on `ImageResponse`, `MusicResponse`,
  `SpeechResponse` and `VideoResponse` is renamed `ProviderFinishReason`.**
  The value is unchanged: the provider's string, verbatim.
- **BREAKING — a batch item reports its outcome in `State` and `Cause`.**
  Each `Response` from `BatchHandle.Wait` or `Poll` has `State` `JobSucceeded`
  or `JobFailed`. A failed item has a `Cause` (`*JobFailure`) and no
  `FinishReason` or `FinishMessage`: the provider's failure status
  (`"errored"`, `"batch_expired"`, an error code) moved from `FinishReason` to
  `Cause.Status`, and its error message from `FinishMessage` to
  `Cause.Message`. Branch on `item.State == llmkit.JobFailed`.
- **BREAKING — `JobFailure.TimedOut` is replaced by `JobFailure.Code`.**
  `Code` is a `JobFailureCode`: `FailureError`, `FailureExpired`,
  `FailureCancelled`, `FailureTimeout` or `FailureMissing`. `Poll` reports
  it too: an OpenAI batch whose status is `expired` has `Code`
  `FailureExpired`, and `cancelled` has `FailureCancelled`. Replace
  `cause.TimedOut` with `cause.Code == llmkit.FailureTimeout`;
  `errors.Is(err, ErrPollTimeout)` still matches the poll deadline.
- Batch items carry `ID` and `Model` from the provider's response body.
- **BREAKING — `Request.Tools` is `[]ToolDefinition`.** A `ToolDefinition`
  holds the name, description and input schema of a tool. `Tool`, with its
  `Run` function, stays the type `Agent.AddTool` takes; the Agent sends its
  definition and keeps `Run` to itself.
- `Part` gains the fields `File`, `ToolCall` and `ToolResult`. Image, music,
  video and transcription reject a part kind they do not accept, before any
  HTTP call, with a `*ValidationError` that names the kind, for example
  `parts[1]: image generation does not accept tool_call parts`. A part that
  sets more than one field is rejected on every capability; image generation
  used to ignore a set `Lyrics` or audio field beside `Text`.
- **BREAKING — `Request.ReasoningEffort` is `*string`.** `nil` sends no
  reasoning effort. `Text.ReasoningEffort(level)` and
  `Agent.ReasoningEffort(level)` keep their signatures.
- **BREAKING — a request with no turn fails on field `messages`.** The
  `*ValidationError` used to name the field `user`.
- The Agent and batch reject an option the provider does not take, before any
  HTTP call, with the same `*ValidationError` as `Text.Prompt`. They used to
  send it. A batch prompt with no text and no parts is rejected the same way.
- The builder's model is the `Request`'s model. The `batch_submit` middleware
  event reports it, and a Google cache is created for it.
- **BREAKING — a chat request without max tokens sends none, except to
  Anthropic.** Every request used to carry `max_tokens: 4096` (or the
  provider's key for it) when you set none, so a long answer was cut at 4096
  tokens. Now the provider's own default applies. The Anthropic Messages API
  rejects a request without `max_tokens`, so an Anthropic request still sends
  4096 when you set none. To keep a cap, set it: `.MaxTokens(4096)`.
- **BREAKING — the `CacheTTL` option is removed.** It reached only
  `BatchHandle.Wait` and `Poll`, which create no cache, so it had no effect.
  Use `Text.CacheTTL(d)` instead.

- `Response.ID` and `Response.Model` carry the response id and the model the
  provider reports. `Prompt`, `Stream`, `Agent.Prompt` and `DecodeResponse`
  fill them, and `EncodeResponse` writes them back. Each is `nil` when the
  response carries none, as on Bedrock. `Model` can differ from the requested
  model: OpenAI returns the dated snapshot, and Google returns the served
  version.
- `Text.Request(req)` sets the whole `Request` on the text builder: its model, system
  prompt, messages, tools, schema and options. It replaces what the chain set
  before it, the text, image and file parts included; a chain method after it
  changes its own field. A request from `DecodeRequest` is sent unchanged by
  `.Prompt(ctx, "")`. Caching, its TTL, middleware, `Raw` and
  `Protocol` are kept.
- `DecodeRequest(provider, chatWireShape, wire)` decodes an OpenAI Chat
  Completions request into a `Request`, the inverse of `EncodeRequest`. It
  reads the model, a leading system turn, user and assistant turns with text
  content, and every option the provider takes. `max_tokens` and
  `max_completion_tokens` both set `MaxTokens`. A bare-string `stop` is a
  one-item list, `"stream": false` is ignored, and a `developer` turn is the
  system turn for OpenAI and OpenRouter, whose APIs define that role; other
  providers reject it on the turn's role. An integer option takes an
  integral number in any notation, such as `4096.0`, and rejects a fraction.
  A number out of range, such as `1e999`, fails on its own field. Any other field, such as `"stream": true`, `tools`, `response_format` or a content list, fails with a
  `*ValidationError` that names it, for example `messages[1].tool_calls`.
  Other wire shapes fail on field `chatWireShape`. Bytes after the body
  object fail on field `body`; trailing whitespace passes.
- `Text.CacheTTL(d)` and `Agent.CacheTTL(d)` set how long the cache that
  `.Caching()` creates lives.
  Google resource caching sends it on the cache-create request; without it,
  Google's default TTL (3600 s) applies. Other providers ignore it. The TTL
  is positive whole seconds: `CacheTTL(0)`, a negative TTL and
  `1500*time.Millisecond` fail the call with a `*ValidationError` on field
  `cacheTTL`.

- `EncodeRequest(provider, chatWireShape, req)` encodes a chat `Request` for a
  provider without a key or a network call. It returns `WireRequest{Path,
  Headers, Body}`: the endpoint path with the model filled in, the content
  headers (such as `anthropic-beta`), and the body. Your send path adds the
  base URL, the key and your own headers.

- **Streaming with the Responses protocol.** A stream with `Protocol("responses")`
  now posts to `/v1/responses` and reads its events: text deltas, the finish
  status and token usage. It used to fail validation.

### Changed

- **BREAKING — a `Message` is a role plus ordered `Parts`.** Text, images,
  files, tool calls and tool results are parts of `Message.Parts`. One
  assistant turn can carry text and tool calls together. `Message.Content`,
  `Message.ToolCalls`, `Message.ToolResult`, `Request.Files`,
  `Request.Images` and `InputImage` are removed; put the same content in
  `Message.Parts`. `SaveHistory` writes version 2, and `LoadHistory` rejects
  a version 1 document.
- **BREAKING — `Response.Text` is a method, and `Response.Parts` holds the
  reply.** `Parts` holds the assistant turn as ordered text and tool-call
  parts. `resp.Text()` joins the text parts, and `resp.ToolCalls()` returns
  the tool-call parts. Replace `resp.Text` with `resp.Text()`.
- **BREAKING — a failed Agent call leaves the history unchanged.** Once an
  Agent call has started, an error restores the history to what it was
  before the call. Before, the history kept the user turn, assistant turns
  and tool results of the failed call. The new `Agent.UnsavedTurns()`
  returns those turns, in order. It is empty after a call that succeeded or
  was rejected before it started. The call returns the error that stopped
  it, as before.
- **BREAKING — every request times out after 600 seconds without data.**
  The client waits at most 600 seconds for the response headers, and for
  each next chunk of the body. A long stream that keeps sending does not time
  out. Before, a request waited with no limit. The new `c.Timeout(d)` sets
  another limit, and `c.Timeout(0)` turns it off. A timeout error matches
  `context.DeadlineExceeded`. The new field `Provider.Timeout` holds the
  limit. Zero means the 600-second default, and a negative value turns it
  off.

- **BREAKING — a rejected request for a listed model names the facts it
  contradicts.** When the provider answers 400 or 422, `APIError.Hint` names the
  stated facts the request contradicts, for example `catalogue:
  heygen/heygen-video-1 lists no last frame, at most 15 seconds`. It covers
  image input, aspect ratio and image size on image; image-to-video, last
  frame, reference images, maximum duration, resolution and aspect ratio on
  video; and speech style on speech. `Error()` appends `; ` and the hint, so
  code that matched the whole error text sees new text. The hint is empty
  for a model the SDK does not list, for a fact no source states, and for
  any other status.
  Middleware post events get the same error, hint included.

- **BREAKING — `Models.List(ctx)` lists models live, and the compiled-in
  list is gone.** `c.Models.List(ctx)` calls each configured provider's
  models endpoint and returns a `LiveResult`: the models from every provider
  that answered, plus a per-provider `Errors` map. It takes the place of
  `Models.Live(ctx)`, which is removed. The synchronous `Models.List()` and
  `Models.Get(id)`, which read a list compiled into the SDK, are removed. Use
  `c.Models.Provider(p).Get(ctx, id)` to look up one model. Vertex and
  Bedrock still report a `ProviderError` with `Kind` `"not_supported"` in
  `LiveResult.Errors`.
- **Each client caches the live model list for one hour.** A repeat
  `Models.List(ctx)` or `Provider(p).List(ctx)` within the hour makes no HTTP
  call, and `Provider(p).Get(ctx, id)` answers from the cached list when it
  holds the ID. A failed call is not cached. Each list is kept per provider, base URL
  and API key, so a call sent to another endpoint or with another key
  makes its own request. The new `Models.Fresh()` makes
  the call again and refills the cache; it carries through `Provider(p)`.
  Sends never read the cache. A list served from the cache fires no
  middleware event.
- **BREAKING — a model that states it lacks a feature no longer blocks the
  request by itself.** A seed image, a last frame, reference images, image
  parts or a speech style sent to such a listed model now reaches the
  provider, which answers. The SDK still rejects it before sending where the
  provider ignores the field without an error, such as a speech style on
  OpenRouter. Where the provider's request has no field for the input, the
  error says so, for example `zhipu has no seed frame request`. A request
  with two such inputs reads `grok has no seed frame and last frame
  request`. The speaker-count and image-count limits are unchanged.

- **BREAKING — `DecodeRequest` reads an integer option's decimal text
  exactly.** `max_tokens`, `seed` and `top_k` are read as digits times a power
  of ten, never as a `float64`. `9007199254740993.0` and
  `9.007199254740993e15` decode to `9007199254740993`; before, they rounded to
  `9007199254740992`. A fraction such as `9007199254740991.5` is a
  `ValidationError`; before, it rounded to a whole number and was accepted.
  A value outside int64 is still a `ValidationError`, and `1e3` and `5.0`
  still decode to `1000` and `5`.

- **BREAKING — `Response.FinishReason` is a canonical `FinishReason`.** It
  holds one of five values shared by every provider: `FinishStop`,
  `FinishLength`, `FinishToolCalls`, `FinishContentFilter` or `FinishOther`,
  and is empty when the provider reported none. Anthropic `end_turn` is
  `FinishStop`, Anthropic `refusal` and Google `SAFETY`, `RECITATION`,
  `BLOCKLIST`, `PROHIBITED_CONTENT` and `SPII` are `FinishContentFilter`, and
  a Responses `incomplete` is `FinishLength` or `FinishContentFilter` by its
  `incomplete_details.reason`. A value with no canonical meaning is
  `FinishOther`. The provider's own string moved to
  `Response.ProviderFinishReason` (`*string`). Code that compared
  `*resp.FinishReason` to a provider string no longer compiles; compare
  `resp.FinishReason == llmkit.FinishLength`, or read
  `resp.ProviderFinishReason` for the provider's string.
- **BREAKING — `EncodeResponse` writes the target format's own finish
  reason.** It keeps `ProviderFinishReason` when the target format has that
  value with the same meaning, so a same-format round trip is exact, and
  otherwise writes that format's value for the canonical reason: an Anthropic
  `end_turn` encoded for OpenAI is `stop`. A reason the target format cannot
  express is written as that format's fallback value: `FinishOther` is `stop`
  for OpenAI, `end_turn` for Anthropic and Bedrock, `OTHER` for Google and
  `completed` for Responses; `FinishToolCalls` is `STOP` for Google and
  `completed` for Responses; `FinishContentFilter` is `end_turn` for Bedrock.
- **`Response.ChatWireShape` (`*string`) names the format a reply was
  decoded from,** such as `"ChatAnthropic"`. One-shot, stream, batch and agent
  replies set it; it is nil on a `Response` you build yourself. When it equals
  the target format, `EncodeResponse` writes `ProviderFinishReason` verbatim
  even when the value has no canonical meaning: an Anthropic `pause_turn`
  decodes as `FinishOther` and encodes back as `pause_turn`.
- **BREAKING — `EncodeResponse` rejects a format the provider does not
  serve.** It returns a `*ValidationError` with `Field` `"chatWireShape"`, for
  example for `EncodeResponse("vertex", "", resp)`, since Vertex serves no
  chat format. `EncodeResponse("openai", "ChatOpenAI", resp)` is unchanged.
- **BREAKING — `Response.State` is a `*JobState`.** It is nil on a reply
  that is not a batch item, and points at `JobSucceeded` or `JobFailed` on a
  batch item. Compare `resp.State != nil && *resp.State == llmkit.JobFailed`.
- **`EncodeResponse` for OpenAI Chat Completions writes `object`
  (`"chat.completion"`), `choices[0].index` (`0`), `choices[0].message.role`
  (`"assistant"`) and, when the response has one, `created`.**
- **Bedrock replies now report a finish reason.** `Response.FinishReason`
  and `ProviderFinishReason` are read from `stopReason`, and `EncodeResponse`
  writes it.
- **The Vertex and Gemini music replies read the filtered reason at one
  declared path.** Vertex reads `predictions[0].raiFilteredReason`.

- **Every body is written without HTML escaping.** Chat, stream, the Agent,
  batch, image, speech, music, video, transcription, caching, the Google
  file-upload metadata and the telemetry export write `<`, `>` and `&` as they
  are, the bytes the TS and Rust SDKs send. They used to go out as
  `\u003c`, `\u003e` and `\u0026`.
- **BREAKING — U+2028 and U+2029 are written as `\u2028` and `\u2029`
  everywhere**, a provider's own text included, such as a tool call's
  arguments or a replayed turn. The escape keeps the same JSON value. The
  bytes change only on a Go older than 1.27 or with
  `GOEXPERIMENT=nojsonv2`, where the SDK used to send the characters inside
  that text.
- A tool call with an empty `Input` sends `{}` in every request, as nil and
  `null` do. It used to fail with a `ValidationError`.
- **BREAKING — a provider's `"input": ""` is an argument value.** In an
  Anthropic, Google or Bedrock reply, the call's `Input` is `""`, and the
  next request sends it. It used to decode as no input. Only `null` reads as
  no input.
- **BREAKING — `SaveHistory` rejects a tool call whose `Input` is empty but
  not nil.** It returns a `*ValidationError` on `messages[i].parts[j]`, as
  for any `Input` that is not JSON. It used to save the call with no input.
  Set `Input` to nil for a call with no input. A non-nil `Input` that is not
  JSON now returns that `*ValidationError` too; it used to return a
  `*json.MarshalerError`.
- **BREAKING — a saved provider turn must be one JSON value of its format's
  kind.** `LoadHistory` and every request (`Text`, stream, batch, the Agent,
  `EncodeRequest`) return a `ValidationError` on
  `messages[i].provider_turn` when the turn's text is not JSON, or is an
  object where the format replays an array (Anthropic, Responses) or an array
  where it replays an object (OpenAI Chat Completions, Google). Such a turn
  used to be sent as it was, or to fail when the body was written.
- **BREAKING — `EncodeRequest` rejects a provider with no chat wire
  shape,** such as `assemblyai`, with a `*ValidationError` on
  `chatWireShape`. It used to return a chat body.

- **BREAKING — `Request` is the one form of a chat call.** `Request.User` is
  removed: put the final prompt in `Messages` as the last `user` message.
  `Files` and `Images` attach to that message. `Request` gains `Model` (it
  wins over the builder's and the client's model), `Tools`, and the options
  `MaxTokens`, `Temperature`, `TopP`, `TopK`, `Stop`, `Seed`,
  `FrequencyPenalty`, `PresencePenalty`, `ReasoningEffort`, `ThinkingBudget`
  and `SafetySettings`.

- **BREAKING — the chat `With*` options are removed.** Use the builder
  methods instead: `WithTemperature` becomes `.Temperature(v)`, and the same
  holds for `WithTopP`, `WithTopK`, `WithMaxTokens`, `WithStopSequences`
  (`.StopSequences`), `WithSeed`, `WithFrequencyPenalty`,
  `WithPresencePenalty`, `WithThinkingBudget`, `WithReasoningEffort`,
  `WithSafetySettings`, `WithCaching` (`.Caching()`), `WithMiddleware`
  (`.AddMiddleware`) and `WithMaxToolIterations`. `WithHTTPClient`
  and `WithPollTimeout` remain, for `BatchHandle.Wait` and `Poll`.

- **BREAKING — a mask is accepted only on an OpenAI request with reference images.** A
  mask on any other image request is rejected before the request is sent.

- **BREAKING — image input limits are per model, and the provider-level count is gone.**
  The provider-level count mixed two kinds of number: wire limits, and
  provider maxima (Google 14, OpenAI and Grok 16) that no source confirmed.
  When a provider raised its limit, image generation rejected calls the
  provider would accept. Image generation now rejects image parts for a
  model that takes none (OpenRouter, Recraft and Vertex models). It rejects
  more images than the model's limit when the catalogue states one. Every
  other model sends all image parts and lets the provider decide.
  Migration: read `ModelInfo.Image.ImageInput` and
  `ModelInfo.Image.MaxInputImages` instead of the provider-level count.

- **BREAKING — the module path is now `github.com/aktagon/llmkit-go/v3`.**
  Go releases a major version under a new import path. Update `go.mod` and
  every import from `github.com/aktagon/llmkit-go/v2` to
  `github.com/aktagon/llmkit-go/v3`, then run `go mod tidy`.

- **Text parts join with a newline.** The text builder joins parts added with
  `Text(...)` and the prompt with a newline. It used to join them with a space,
  so the request no longer depends on which SDK sent it.

- **BREAKING — an unreported usage dimension or finish signal is now absent, not zero.**
  The six `Usage` dimensions (input, output, cache read, cache write, reasoning,
  cost) and the finish reason / finish message on every response container are
  now `*int` / `*float64` / `*string`. Previously a provider that reported no
  cached tokens and one that never mentioned caching both produced `0`, and an
  unreported cost read as a free request.

  Migration: `resp.Usage.Input` is now `*int`; dereference after a nil check, or use the value only when reported.

  Aggregation across agent turns is **absorbing** — a total is reported only when
  every turn reported that dimension, so a partial sum is never presented as a
  total. Telemetry now exports a usage attribute when the value is *reported*,
  zero included, instead of when it is greater than zero.

### Removed

- **BREAKING — Vertex image generation removed.** Google shut down the Imagen endpoints.
  Image generation on Vertex now fails with a validation error before any
  request is sent. Vertex music and video are unchanged, and the Vertex default
  model is now `lyria-002`.
- **BREAKING — the image safety filter is removed.** `Image.SafetyFilter`,
  `WithImageSafetyFilter` and the `ImageSafetyFilter*` constants are gone.
  No provider accepted a safety threshold, so every call returned a
  validation error. Delete the call; `Image.SafetySettings` stays.
- **BREAKING — `providers` holds only provider names, the roster and the
  types a caller reaches.** It keeps `ProviderName`, the provider constants,
  `Parse`, `ChatOpenAI` and the other chat wire-shape names, `Info`, `List`
  and `ProviderInfo`. It also declares `Event`, `Usage`, `MiddlewareFn`,
  `MiddlewarePhase`, `MiddlewareOp`, `FinishReason`, `JobFailureCode` and
  `Support` with their constants, and package `llmkit` aliases them.
  `llmkit.New(providers.Google, key)` keeps compiling.
- **BREAKING — the config lookups and generated tables are no longer
  public.** `providers.ImageGenConfig`, `VideoGenConfig`, `SpeechGenConfig`,
  `MusicGenConfig`, `CachingConfig` and the other `*Config` functions are
  gone. So are the types they return (`ImageGenDef`, `ImageModelDef`,
  `VideoGenDef` and the rest), the option and usage tables
  (`OptionOverrides`, `SupportedOptions`, `UsagePaths`), the `ImageInput*`
  constants and the `Parse*ModelsResponse` functions. The constants of those
  tables are gone too, such as `AuthBearerToken`, `CachingExplicit`,
  `OptionTemperature`, `VideoShapeVeo`, `OtelAttrModel` and
  `TelemetryTracesPath`. Read model facts from the `ModelInfo`
  hints: `info, err := c.Models.Provider(p).Get(ctx, "gpt-image-1")`, then
  `info.Image.MaxInputImages`. In place of
  `CachingConfig`, ask `c.Supports(llmkit.CapCaching)`.
- **BREAKING — `ImageOption`, `MusicOption`, `SpeechOption` and their
  `With*` functions are removed.** No exported function took them. Set the
  same values on the `c.Image`, `c.Music` and `c.Speech` builders:
  `WithAspectRatio(r)` becomes `.AspectRatio(r)`, `WithImageSize(s)` becomes
  `.ImageSize(s)`, and `WithIncludeText()` becomes `.IncludeText()`. The same
  holds for the other `WithImage*`, `WithMusic*` and `WithSpeechMiddleware`
  functions. `TranscriptionOption` and `VideoOption` stay, for
  `TranscriptionHandle.Wait`, `Poll` and `VideoHandle.Wait`.
- **BREAKING — Google video no longer runs the Veo preview models.** Google
  shut down the Gemini API Veo preview models, such as
  `veo-3.1-generate-preview`. A 2.x call that names one now fails. The
  `google` provider now serves `gemini-omni-1.1-flash` on the Interactions API
  (see Added). It takes text only. The SDK rejects a seed image before send,
  as it did for Veo. Veo stays available on Vertex.
- **BREAKING — nine types that no exported function takes are unexported.**
  `ImageRequest`, `MusicRequest`, `SpeechRequest`, `SpeechLine`,
  `SpeechSpeaker`, `TranscriptionRequest`, `VideoRequest`, `LifecycleConfig`
  and `StreamCallback` are gone. No exported function, method or field took
  or returned them. Build each request on the `c.Image`, `c.Music`,
  `c.Speech`, `c.Transcription` and `c.Video` builders.

### Fixed

- **The `OpModelsList` and `Support` docs are correct.** The `OpModelsList`
  doc named `Models().Live()`, which this release removes. It now names
  `Models.Provider(p).List` and `Get`. The `Support` doc named an internal
  config field. It now states when `SupportNo` blocks a request.

- `Agent.Prompt` leaves the history unchanged when it rejects the request,
  for example an option the provider does not take. The rejected user turn
  used to stay in the history, so the next prompt sent two user turns.

- **OpenAI batch failures show the provider's error.** Waiting on an OpenAI
  batch now also reads its error file. A failed request's `Cause.Status` is the
  provider's error code (for example `batch_expired`), and its `Cause.Message`
  is the provider's error message.
- **A batch result succeeds only when the provider says it did.** A result line
  with a failure status and an empty body reads as failed, not as a success
  with empty text.
- **A batch returns one response per prompt, even when the last one has no
  result.** The list length comes from the batch's request count, so a missing
  last request keeps its slot, with `Cause.Code` `FailureMissing`.
- **Batch results are matched to prompts by request id, not by line order.**
  Providers return batch results in any order, and a failed request used to be
  dropped, so later answers moved up one place. Waiting on a batch now returns
  one response per prompt, at the prompt's index. A failed request keeps its
  slot with empty text, `State` `JobFailed`, the provider's result status in
  `Cause.Status` (`errored`, `expired`, `canceled`, or `error`) and the provider's
  error message in `Cause.Message`. A request with no result has `Cause.Code`
  `FailureMissing`. Results for request ids this SDK did not assign follow in file
  order.

- **Anthropic streams report the finish reason.** It was read from the
  `message_stop` event, which never carries it, so it was always null. It is
  now read from `message_delta`.
- **Anthropic streams report input tokens.** The input count on the
  `message_delta` event was ignored, so a streamed response's input usage
  was null.
- **Parallel tool results on AWS Bedrock.** After a reply with several tool
  calls, the agent sent one user message per result, and Bedrock rejected the
  request with 400. The results now go in one user message, in call order.

## [2.2.3] — 2026-10-27

### Fixed
- `Text.History(...).Prompt(ctx, text)` now sends `text` as the last user
  turn, after the history. Before, the request ended at the history and the
  prompt was never sent. Images and files attached to the prompt are sent on
  that turn too.

## [2.2.2] — 2026-10-07

### Changed
- Source and doc comments ship again, so `go doc` and pkg.go.dev show descriptions.
- The error for a chat protocol on a terminal other than `Prompt` no longer ends with an internal reference.
- The video example no longer shows a keychain command; set `XAI_API_KEY` in your environment.

## [2.2.1] — 2026-10-04

### Fixed

- OpenAI Responses protocol: gpt-5 and o-series models now send the output-token cap as `max_output_tokens`. They sent `max_completion_tokens`, which the Responses API rejects with HTTP 400.
- Anthropic requests no longer send `anthropic-beta: files-api-2025-04-14`. The Files API left beta, and with that header an upload returned the older response shape, without `expires_at`.

## [2.2.0] — 2026-07-25

### Added

- `DecodeResponse(provider, chatWireShape, body)` turns a provider's chat response body into a `Response`, the same way the client reads it. `EncodeResponse(provider, chatWireShape, resp)` writes a `Response` back into that provider's body shape. Both are pure functions: no client, no key, no network. `EncodeResponse` returns a `*ValidationError` for a field it cannot write back faithfully.

## [2.1.0] — 2026-07-22

### Fixed

- Middleware now runs for speech generation and transcription requests, as the new `speech_generation` and `transcription` operations, and its pre phase can veto them. Before, these requests ran no middleware, so a policy hook could not block them. For transcription it runs on the sync and async calls, not on waits or polls.

## [2.0.1] — 2026-07-19

### Security

- Fixed: an API key could appear in error output. On a failed request to a query-parameter-authenticated provider (Google), transport errors embedded the full request URL — which carries the key as a `?key=` query parameter — so logging the error could leak the key. Errors now omit the URL.

## [2.0.0] — 2026-07-19

### Breaking

- Module import path is now `github.com/aktagon/llmkit-go/v3` (Go semantic import versioning for v2+). Update every import — `import llmkit "github.com/aktagon/llmkit-go/v3"`, `github.com/aktagon/llmkit-go/v3/providers`, `go get github.com/aktagon/llmkit-go/v3` — and the CLI install `go install github.com/aktagon/llmkit-go/v3/cmd/llmkit@latest`. No source changes beyond the path.
- Clean async-job API. Batch is now a single async terminal on the `Text` builder — `c.Text.<chain>.Batch(ctx, "q3", "q4")` returns a `BatchHandle` (batch is a text execution mode, parallel to `Stream`), and `handle.Wait(ctx)` blocks for the ordered results. The old two-terminal surface is collapsed: the blocking `c.Text.Batch(...)` (which returned `[]Response`) and `c.Text.SubmitBatch(...)` are both gone — `Batch` now returns the handle, and the blocking one-liner is the compose `h, _ := c.Text.<chain>.Batch(ctx, ...); h.Wait(ctx)` (no `run()` sugar). `BatchHandle.Wait`/`Poll` are unchanged. Migration: `c.Text.<chain>.SubmitBatch(ctx, ...)` → `c.Text.<chain>.Batch(ctx, ...)`; the old blocking `c.Text.<chain>.Batch(ctx, ...)` → `h := c.Text.<chain>.Batch(ctx, ...); h.Wait(ctx)`.

### Added

- Typed telemetry error kind. The middleware `Event` carries a typed `ErrType` set structurally from the error, and the OTLP span's `error.type` attribute now derives from it rather than from string classification of the message. Additive.

### Fixed

- Streamed OpenAI usage is no longer `0`: the SDK opts into `stream_options.include_usage` per provider (OpenAI), so streamed calls report real input/output token counts.
- A batch with an errored or unparseable result line now returns the successful subset instead of discarding the whole batch.
- The `modelsList` middleware op now fires real client hooks.
- `WithCapability(...)` now filters the scoped provider list.
- A malformed 2xx speech-generation body is now a typed decoding error instead of silent empty audio.
- Multipart field names and filenames are escaped in the file-upload request.
- The per-request `anthropic-beta` header is sent on batch submit, so a file-referencing batch item no longer 400s.

## [1.1.0] — 2026-06-09

### Added

- Video generation — `c.Video.Model(id).Submit(ctx, prompt)` returns a `VideoHandle` immediately; `h.Wait(ctx)` polls until the job finishes and returns `VideoResponse{ Videos []VideoData, Usage, FinishReason, FinishMessage }`. Each `VideoData` carries `URL`, `MimeType`, and `DurationSeconds` (and `Bytes` for providers that return inline data). One provider so far: xAI Grok Imagine (`grok-imagine-video`), which delivers a temporary hosted URL — download it yourself. The handle holds the request id, so `Wait` resumes across process boundaries.
- Music generation — `c.Music.Model(id).Generate(ctx, prompt)` produces audio from a text prompt, with an optional `.Lyrics(...)` chain method for models that support vocals. Returns `MusicResponse{ Audio []AudioData, Text, Usage }` carrying decoded audio bytes. Three providers: Vertex Lyria 2 (`lyria-002`, instrumental WAV), Google Lyria 3 (`lyria-3-pro-preview` / `lyria-3-clip-preview`, MP3 with lyrics), and MiniMax (`music-2.6`). Instrumental-only models reject lyrics before the request is sent. New `parts.Lyrics(...)` Part constructor.
- `Response.FinishReason` and `Response.FinishMessage` — provider stop signal + free-text explanation passed through verbatim on `c.Text.Prompt`, `c.Agent.Prompt`, `c.Text.Batch`, and `c.Text.Stream` (the latter via the trailing `*TextStream.Response().FinishReason`). Examples: Anthropic `stop_reason`, OpenAI `choices[0].finish_reason`, Google `candidates[0].finishReason`. Both fields are zero-value (empty string) when the provider response carries no signal. Streaming reads an `event_name:json.path` locator — Anthropic captures from the `message_stop` event body; OpenAI/Grok/Google use last-non-empty-wins on the data frames; Google additionally filters `FINISH_REASON_UNSPECIFIED`. Bedrock Converse streaming is not yet wired (the SDK does not support Bedrock streaming at all today).
- `ImageResponse.FinishReason` and `ImageResponse.FinishMessage` — same shape on `c.Image.Generate`. Google populates both (including `IMAGE_OTHER` / `SAFETY` / `MAX_TOKENS` reasons that previously vanished into "no image returned"); Vertex Imagen surfaces `predictions[0].raiFilteredReason` as `FinishReason`; OpenAI Images API and xAI Grok have no equivalent fields and leave them empty. Callers can now render a useful message when `len(resp.Images) == 0` instead of synthesizing one.

## [1.0.0] — 2026-05-09

### Breaking

- Legacy free-function layer removed from the public API. `llmkit.Prompt`, `llmkit.PromptStream`, `llmkit.GenerateImage`, `llmkit.UploadFile`, `llmkit.PromptBatch`, `llmkit.SubmitBatch`, `llmkit.WaitBatch`, `llmkit.Agent` (struct) are gone. Use the typed builder reachable via `llmkit.New(name, key)`:
  - `c.Text.System(...).Prompt(ctx, msg)` — replaces `llmkit.Prompt`.
  - `c.Text.<chain>.Stream(ctx, msg)` — replaces `llmkit.PromptStream`; returns `iter.Seq2[string, error]`.
  - `c.Image.Model(id).<chain>.Generate(ctx, msg)` — replaces `llmkit.GenerateImage`.
  - `c.Upload.Path(p).Run(ctx)` — replaces `llmkit.UploadFile`.
  - `c.Text.<chain>.Batch(ctx, prompts...)` / `.SubmitBatch(ctx, prompts...).Wait(ctx)` — replaces the batch trio.
  - `c.Agent.<chain>.Prompt(ctx, msg)` — replaces `llmkit.NewAgent` + `Agent.Chat`.
- `Text(string) Part` and `Image(string, []byte) Part` package-level constructors removed; use the `parts/` sub-package: `import "github.com/aktagon/llmkit-go/parts"` then `parts.Text("...")` / `parts.Image(mime, bytes)`.

### Added

- Chain-field propagation lint (`make lint-propagation`). Catches the silent-drop bug class where a typed-builder chain method exists but no helper module reads the field. Runs at every `make check`.
- `*Agent` typed builder now propagates eight sampling/decoding chain methods that had been silently dropped since plan-016 phase 2b: `TopP`, `TopK`, `FrequencyPenalty`, `PresencePenalty`, `Seed`, `StopSequences`, `ThinkingBudget`, `ReasoningEffort`.
- `*Agent.MaxToolIterations(n)` chain method caps the tool-call/response loop depth (default 10). Previously reachable only via the legacy `WithMaxToolIterations` option, now exposed as a typed-builder chain method.
- `*Upload.Bytes()` is now wired end-to-end (was previously a stub returning "not yet wired"). Either `Path()` or `Bytes()` plus `Filename()` works; `MimeType()` overrides the filename-extension–based detection. The internal `uploadFile` signature changed to `(ctx, p, data, name, mime, opts...)` — caller-supplied bytes; not part of the public API.
- `*TextStream` trailing-handle replaces the bare `iter.Seq2[string, error]` previously returned by `*Text.Stream`. Range over `stream.Chunks()` to consume deltas; `stream.Response()` carries the accumulated `Response` (text + token counts) once the loop ends, and `stream.Err()` exposes any terminal error. Mirrors the `bufio.Scanner` / `io.Reader` Go idiom of "stream of items + terminal handle".

### Changed

- **Breaking**: `*Text.Stream(ctx, msg)` now returns `*TextStream` instead of `iter.Seq2[string, error]`. Migration: replace `for chunk, err := range stream { ... }` with `for chunk, err := range stream.Chunks() { ... }`. Existing chain config is unaffected.

### Removed

- `Caching()` chain method on `*Image` builder. The legacy `GenerateImage` runtime never accepted a caching option, so the chain method had been a silent no-op since plan-016 phase 2b. Restore once image-gen caching is plumbed end-to-end.

## [0.2.0] — 2026-05-08

### Breaking

- `ImageRequest.ReferenceImages` (and the `ImageInput` type) is removed. Use `Parts []Part` instead, with the package-level `Text(...)` and `Image(...)` constructors. Migration: `{Prompt: "X", ReferenceImages: [{MimeType: m, Bytes: b}]}` becomes `{Parts: []Part{Text("X"), Image(m, b)}}`. Pure text-to-image callers using only `Prompt: "X"` are unaffected.
- `ImageRequest` now requires exactly one of `Prompt` or `Parts` to be set (XOR). Both empty or both set returns `*ValidationError`.
- `Image` (the legacy text-generation vision-input struct on `Request.Images`) is renamed to `InputImage`. Frees the `Image()` Part constructor name. The `Image` symbol is now a function (`func Image(mime string, b []byte) Part`).
- Multi-reference compositional generation now works by ordering the parts slice (e.g., `[Text("Person:"), Image(refA), Text("Outfit:"), Image(refB), Text("Generate ...")]`) — the wire shape preserves caller-controlled ordering.

### Added

- `Part`, `MediaRef` types and `Text(string) Part` / `Image(string, []byte) Part` constructors at the package level. Universal multimodal atom shared across capabilities.

## [0.1.5] — 2026-05-05

Note: this release contains a behaviour change typical of a minor bump. It shipped as a patch because tagging followed the existing `v0.1.x` cadence; the practical impact on `go get -u` users is the same either way. Pin to `v0.1.4` if you need the prior (broken) behaviour.

### Fixed

- `WithThinkingBudget(N)` now produces `{"thinking": {"budget_tokens": N, "type": "enabled"}}` for Anthropic, instead of a flat `"thinking.budget_tokens"` key the server silently ignored. **Behaviour change**: callers that already passed `WithThinkingBudget` will now actually engage Anthropic extended thinking on supported models — expect higher latency and additional reasoning tokens in `Response.Tokens.Reasoning`. No code change required to opt in. To opt out, omit the option.
- Provider option overrides with dotted JSON keys (e.g. Google's `thinkingConfig.thinkingBudget`) are now correctly nested. Previously such options were dropped silently.

### Added

- `setNestedField` and `mergeIntoParent` internal helpers shared between options and structured-output handling.

## [0.1.4] — earlier

See git history.
