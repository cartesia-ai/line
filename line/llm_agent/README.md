# LLM Agent Module for Line SDK

A unified interface for building LLM-powered voice agents with 100+ provider support via LiteLLM.

## Quick Start

```python
import os

from line.llm_agent import LlmAgent, LlmConfig, end_call
from line.voice_agent_app import AgentEnv, CallRequest, VoiceAgentApp

async def get_agent(env: AgentEnv, call_request: CallRequest):
    return LlmAgent(
        model="gemini/gemini-2.5-flash-preview-09-2025",
        api_key=os.getenv("GEMINI_API_KEY"),
        tools=[end_call],
        config=LlmConfig.from_call_request(call_request),
    )

app = VoiceAgentApp(get_agent=get_agent)
app.run()
```

## Models (via LiteLLM)

| Provider | Model format |
|----------|--------------|
| **OpenAI** | `gpt-5-nano`, `gpt-5.2` |
| **Anthropic** | `anthropic/claude-haiku-4-5-20251001`, `anthropic/claude-sonnet-4-5` |
| **Google** | `gemini/gemini-2.5-flash-preview-09-2025` |

See [LiteLLM docs](https://docs.litellm.ai/docs/providers) for 100+ more providers.

## Configuration

```python
config = LlmConfig(
    # Behavior
    system_prompt="You are a helpful assistant.",
    introduction="Hello!",  # Sent on CallStarted

    # Sampling
    temperature=0.7,
    max_tokens=1000,
    top_p=0.9,
    stop=["\n\n"],
    seed=42,

    # Penalties
    presence_penalty=0.1,
    frequency_penalty=0.1,

    # Resilience
    num_retries=3,
    fallbacks=["anthropic/claude-haiku-4-5-20251001"],
    timeout=30.0,

    # Provider-specific options
    extra={"logprobs": True},
)
```

### Creating Config from CallRequest

Use `LlmConfig.from_call_request()` to automatically extract configuration from incoming call requests with sensible defaults:

```python
from line.llm_agent import LlmAgent, LlmConfig

async def get_agent(env, call_request):
    return LlmAgent(
        model="gemini/gemini-2.5-flash-preview-09-2025",
        tools=[...],
        config=LlmConfig.from_call_request(call_request),
    )
```

**Priority chain** (highest to lowest):

1. **CallRequest value** - If the API provides `system_prompt` or `introduction`
2. **User fallback** - Your app's custom fallbacks via `fallback_system_prompt` / `fallback_introduction`
3. **SDK default** - Built-in defaults (`FALLBACK_SYSTEM_PROMPT`, `FALLBACK_INTRODUCTION`)

```python
# Provide custom fallbacks for your app (used when CallRequest doesn't specify)
config = LlmConfig.from_call_request(
    call_request,
    fallback_system_prompt="You are a sales assistant for Acme Corp.",
    fallback_introduction="Hi! How can I help with your purchase today?",
    temperature=0.7,  # Additional LlmConfig options
)
```

**Empty string handling**:

- `system_prompt=""` is treated as None and falls back to defaults (a valid system prompt is always required)
- `introduction=""` is preserved (agent waits for user to speak first rather than using a default)

### Speech-Leak Guard (`http_responses` backend)

Some reasoning models occasionally write a tool call's payload into the spoken message — bare JSON arguments (`{"summary": ...}`) or the whole call expression (`record_call_summary({...})`) — instead of, or in addition to, the proper function-call item. Without a guard, the caller hears raw JSON read out loud by TTS.

`SpeechLeakGuardConfig` (opt-in, read only by the `http_responses` backend) buffers streamed spoken text with a small holdback window and scans it for tool-call signatures. On a hit, the LLM invocation is aborted before any tool calls execute or history commits, then retried with a corrective note; if the caller already heard part of the bad attempt, a bridge line is spoken first, and if every attempt leaks, a fallback line is spoken and the turn ends.

```python
from line.llm_agent import LlmConfig, SpeechLeakGuardConfig

config = LlmConfig(
    system_prompt="...",
    speech_leak_guard=SpeechLeakGuardConfig(
        enabled=True,
        # Optional tuning (defaults shown in the dataclass):
        # max_retries=1,
        # retry_reasoning_effort="medium",  # decorrelate the retry
        # bridge_text="Sorry, let me try that again.",
        # fallback_text="I'm having technical difficulties. Should I try again?",
    ),
)
```

For agents whose spoken language can change mid-call, `bridge_text` and `fallback_text` also accept zero-arg callables, invoked at speak time:

```python
speech_leak_guard = SpeechLeakGuardConfig(
    enabled=True,
    bridge_text=lambda: BRIDGE_LINES[current_language()],
    fallback_text=lambda: FALLBACK_LINES[current_language()],
)
```

Every spoken message item is guarded unless it is explicitly labeled with a `phase` in `skip_phases` (default: `{"final_answer"}`). Items with a missing or unrecognized phase label are always guarded — this covers models that predate the Responses API `phase` field (e.g. `gpt-5-mini`, `gpt-4.1`), which never label their messages. Detection pattern, holdback size, the skip set, and the retry note are all configurable — see the `SpeechLeakGuardConfig` docstring.

## Built-in Tools

The SDK provides commonly-used tools out of the box:

```python
from line.llm_agent import end_call, send_dtmf, transfer_call, web_search, http_server_tool, agent_as_handoff
```

| Tool | Type | Description |
|------|------|-------------|
| `end_call` | passthrough | End the call |
| `send_dtmf` | passthrough | Send DTMF tones (0-9, *, #) |
| `transfer_call` | passthrough | Transfer to an E.164 phone number, or a pinned SIP URI such as `sip:7500@pbx.example.com` |
| `web_search` | loopback | Web search with native LLM support or DuckDuckGo fallback |
| `http_server_tool` | factory | Create HTTP webhook tools from JSON schemas |
| `agent_as_handoff` | handoff | Create a handoff tool from another agent |

### End Call

Hangs up the call. Use `description` to instruct when and how the agent should end the call.

```python
from line.llm_agent import LlmAgent, end_call

# Default behavior (conservative - only ends on explicit goodbye)
agent = LlmAgent(model="gpt-4o", tools=[end_call])

# Custom description (fully replaces default)
agent = LlmAgent(model="gpt-4o", tools=[
    end_call(description="End when the customer confirms their order is complete.")
])
```

The default description is conservative: *"ONLY end the call if the user explicitly says
goodbye or indicates they are done."*

### Web Search

Uses native LLM web search when available, falls back to DuckDuckGo:

```python
from line.llm_agent import LlmAgent, web_search

# Default settings
agent = LlmAgent(model="gpt-4o", tools=[web_search])

# Custom settings
agent = LlmAgent(model="gpt-4o", tools=[web_search(search_context_size="high")])
```

### Agent Handoffs

Use `agent_as_handoff` to create a tool that transfers control to another agent:

```python
from line.llm_agent import LlmAgent, LlmConfig, agent_as_handoff, end_call

spanish_agent = LlmAgent(
    model="gpt-4o",
    tools=[end_call],
    config=LlmConfig(
        system_prompt="You are a helpful assistant. Speak only in Spanish.",
        introduction="¡Hola! ¿Cómo puedo ayudarte hoy?",
    ),
)

main_agent = LlmAgent(
    model="gemini/gemini-2.5-flash-preview-09-2025",
    tools=[
        end_call,
        agent_as_handoff(
            spanish_agent,
            handoff_message="Transferring you to our Spanish-speaking agent...",
            name="transfer_to_spanish",
            description="Transfer to a Spanish-speaking agent when requested.",
        ),
    ],
    config=LlmConfig(
        system_prompt="You are a helpful assistant. If the user asks to speak in Spanish, use transfer_to_spanish.",
        introduction="Hello! How can I help you today?",
    ),
)
```

### HTTP Server Tool

Creates an HTTP tool from JSON schemas — no custom function needed. The LLM fills the visible parameters; constants and auth are injected automatically.

```python
from line.llm_agent import http_server_tool

create_ticket = http_server_tool(
    name="create_ticket",
    description="Creates a support ticket.",
    url="https://api.example.com/v1/{tenant_id}/tickets",
    method="POST",
    request_body_schema={
        "type": "object",
        "required": ["subject"],
        "properties": {
            "subject": {"type": "string", "description": "Short summary."},
            "priority": {
                "type": "string",
                "enum": ["low", "medium", "high"],
                "description": "Ticket priority.",
            },
            "source": {"type": "string", "constant_value": "voice_agent"},
        },
    },
    auth={"Authorization": "Bearer ${SUPPORT_API_KEY}"},
    timeout=5.0,
)
```

The LLM sees `tenant_id` (from URL), `subject` (required), and `priority` (optional — not in `required`). It never sees `source` or the API key.

**Path parameters** are inferred from `{param}` in the URL as required strings. Use `path_params_schema` for custom descriptions or types:

```python
update_item = http_server_tool(
    name="update_item",
    description="Update an item.",
    url="https://api.example.com/items/{item_id}",
    method="PATCH",
    path_params_schema={
        "item_id": {"type": "integer", "description": "Numeric item ID."},
    },
    request_body_schema={...},
)
```

**Parameters:**

| Parameter | Description |
|-----------|-------------|
| `url` | Supports `{param}` templating — each variable becomes a required path parameter |
| `path_params_schema` | Optional dict mapping `{param}` names to `{"type": ..., "description": ...}`. If omitted, path params default to required strings |
| `request_body_schema` | Body schema (see schema format below); form-encoded bodies support flat scalar fields only |
| `query_params_schema` | Query string schema — same format but scalars only (no objects/arrays) |
| `auth` | Headers with `${ENV_VAR}` placeholders resolved from `os.environ` at build time |
| `headers` | Additional static headers (must not overlap with `auth` keys) |
| `content_type` | `"application/json"` (default) or `"application/x-www-form-urlencoded"` |
| `timeout` | Request timeout in seconds (must be positive) |
| `is_background` | Run in shielded background task (default `True`) |

**Schema format** (`request_body_schema` / `query_params_schema`):

Both must have `"type": "object"` and a `"properties"` dict. Each property supports:

| Key | Purpose |
|-----|---------|
| `type` | `string`, `integer`, `number`, `boolean`, `array`, `object` (query and form-encoded body fields: first four only) |
| `description` | Shown to the LLM to guide parameter filling |
| `enum` | List of allowed values — constrains LLM output |
| `constant_value` | Hides property from LLM, injects this value into every request. Must match declared `type` |
| `required` (top-level) | List of property names the LLM must fill. Properties not listed are optional |

`constant_value` works at any nesting depth for object properties in `request_body_schema`:

```python
request_body_schema={
    "type": "object",
    "properties": {
        "subject": {"type": "string", "description": "Issue summary."},
        "metadata": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "constant_value": "phone"},
            },
        },
    },
}
```

The LLM sees `subject` only. `metadata.channel` is injected into every request as `"phone"`.

**Query parameter example** (GET request):

```python
search_orders = http_server_tool(
    name="search_orders",
    description="Search orders by status.",
    url="https://api.example.com/orders",
    method="GET",
    query_params_schema={
        "type": "object",
        "required": ["status"],
        "properties": {
            "status": {"type": "string", "enum": ["pending", "shipped"]},
            "limit": {"type": "integer", "description": "Max results."},
            "api_key": {"type": "string", "constant_value": "pk_live_abc"},
        },
    },
)
```

**Response format** — the LLM always receives structured JSON:

```json
{"ok": true,  "status": 201, "body": "{\"ticket_id\": \"TKT-001\"}"}
{"ok": false, "status": 500, "error": "Internal server error"}
{"ok": false, "status": null, "error": "Request timed out after 5.0s."}
```

All inputs are validated at build time — malformed schemas, missing env vars, type mismatches, and parameter name collisions raise `ValueError` immediately.

## Creating Custom Tools

Define custom tools using decorators. The SDK uses the function docstring and `Annotated` parameters to generate the tool schema for the LLM.

### Loopback Tools (Default)

Result is sent back to the LLM for continued generation. Use for information retrieval.

```python
from typing import Annotated
from line.llm_agent import LlmAgent, LlmConfig, end_call, loopback_tool

@loopback_tool
async def get_weather(ctx, city: Annotated[str, "City name"]) -> str:
    """Get weather for a city."""
    return f"72°F in {city}"

# Create agent with custom tool + built-in end_call
agent = LlmAgent(
    model="gpt-4o",
    tools=[get_weather, end_call],
    config=LlmConfig(
        system_prompt="You are a helpful assistant.",
        introduction="Hello! How can I help?",
    ),
)
```

### Passthrough Tools

Response bypasses the LLM and goes directly to the user. Use for deterministic actions.

```python
from typing import Annotated
from line.events import AgentSendText, AgentEndCall
from line.llm_agent import passthrough_tool

@passthrough_tool
async def goodbye_and_hang_up(ctx, message: Annotated[str, "Goodbye message"]):
    """Say a custom goodbye message and end the call."""
    yield AgentSendText(text=message)
    yield AgentEndCall()
```

### Handoff Tools

Transfers control to another agent. After handoff, all future input events are processed by the handoff tool, which routes them to the target agent. Use for multi-agent workflows.

```python
from typing import Annotated
from line.events import AgentHandedOff, AgentSendText
from line.llm_agent import handoff_tool

@handoff_tool
async def transfer_to_billing(
    ctx,
    reason: Annotated[str, "Reason for transfer"],
    event,  # Required: receives AgentHandedOff on first call, then subsequent InputEvents
):
    """Transfer to billing department."""
    # On initial handoff, send a message to the user
    if isinstance(event, AgentHandedOff):
        yield AgentSendText(text=f"Transferring you to billing for: {reason}")

    # Route all events (including initial) to the target agent
    async for output in billing_agent.process(ctx.turn_env, event):
        yield output
```

The `event` parameter is required for handoff tools:
- **First call**: `event` is `AgentHandedOff` - use this to send initial transfer messages
- **Subsequent calls**: `event` is the actual input event (e.g., `UserTextSent`) - route to target agent

### Tool Parameters

The SDK uses the function docstring and `Annotated` parameters to tell the LLM how to use the tool and its parameters.

> **Note:** The first argument to every tool must be `ctx`. This is currently unused but is a placeholder for forward compatibility.

```python
from typing import Annotated, Literal, Optional
from line.llm_agent import loopback_tool

@loopback_tool
async def search_products(
    ctx,
    query: Annotated[str, "Search query"],                                    # Required
    category: Annotated[Literal["electronics", "clothing", "home"], "Category"],  # Required enum
    limit: Annotated[int, "Max results"] = 10,                                # Optional with default
    note: Annotated[Optional[str], "Optional note"] = None,                   # Optional
) -> str:
    """Search products in the catalog."""
    ...
```

### Tool Context

Tools receive a `ToolEnv` object as their first argument (`ctx`):

```python
from line.llm_agent import ToolEnv, loopback_tool

@loopback_tool
async def my_tool(ctx: ToolEnv, ...) -> str:
    # Access turn environment (session metadata)
    print(ctx.turn_env)
```

### Collecting DTMF input

Use `@dtmf_tool` to collect keypad input until `#` or a two-second inter-digit
timeout, then invoke an async callback. It handles the prompt and protects the
collection and callback from speech interruption. See the
[keypad input example](../../README.md#collect-keypad-input) for usage and timeout
settings.

### Long-Running Tools

By default, tool calls are terminated when the agent is interrupted. If you have a tool that takes a long time to complete, use `is_background=True` to keep it running:

```python
from typing import Annotated
from line.llm_agent import loopback_tool

@loopback_tool(is_background=True)
async def search_database(ctx, query: Annotated[str, "Search query"]) -> str:
    """Search the database - may take several seconds."""
    results = await slow_database_search(query)
    return format_results(results)
```

Background tools continue running even if the user interrupts. The result will be included in the next generation once complete.

When a background tool starts, the agent records its call in history with this result under the model's `tool_call_id`, so later completions see that it is already running:

```json
{"status": "in_progress", "message": "Executing the task in the background. Result will be reported later."}
```

This record never reaches the harness, triggers no completion, and does not count toward the speech cutoff below. Each raw value, including a function's `None` return, later adds its own call/result pair and triggers a completion. An async generator that yields only `AgentSendText`, or nothing, has the `in_progress` result changed to `"success"` when it finishes.

Background tools can also yield `AgentSendText` to speak before a tool result:

```python
from line import AgentSendText

@loopback_tool(is_background=True)
async def search_database(ctx, query: Annotated[str, "Search query"]):
    yield AgentSendText(text="Let me check.")
    results = await slow_database_search(query)
    yield format_results(results)
```

Output events pass through directly; only raw results trigger another LLM completion. Consecutive ready results share a completion. Background text is dropped after the first result from any tool in the turn, or once the caller speaks again. The original `max_tool_iterations` limit still applies; results left in the queue reach the model in a later turn.

## Events

**Input Events** (agent receives):

- `CallStarted` - Call initiated
- `UserTextSent` - User speech transcribed
- `UserTurnEnded` - User finished speaking
- `UserDtmfSent` - DTMF tone pressed
- `AgentHandedOff` - Passed to handoff tools on initial handoff

**Output Events** (agent yields):

- `AgentSendText` - Send text to user
- `AgentEndCall` - End the call
- `AgentTransferCall` - Transfer call
- `AgentSendDtmf` - Send DTMF tones
- `AgentToolCalled` - Tool was called
- `AgentToolReturned` - Tool returned result

## Customizing Your Agent's Implementation

While `LlmAgent` handles most use cases, you can create custom agents by wrapping it or implementing the agent protocol directly. This is useful for adding preprocessing, postprocessing, or custom routing logic.

### Wrapping LlmAgent

Create a wrapper class that delegates to `LlmAgent` while adding custom behavior:

```python
from typing import AsyncIterable

from line.agent import TurnEnv
from line.events import AgentSendText, InputEvent, OutputEvent, UserTurnEnded
from line.llm_agent import LlmAgent, LlmConfig, end_call


class GuardrailsAgent:
    """Custom agent that filters blocked topics before processing."""

    def __init__(self):
        self._llm_agent = LlmAgent(
            model="gemini/gemini-2.5-flash-preview-09-2025",
            tools=[end_call],
            config=LlmConfig(
                system_prompt="You are a helpful assistant.",
                introduction="Hello! How can I help you today?",
            ),
        )
        self._blocked_words = ["competitor", "confidential"]

    async def process(self, env: TurnEnv, event: InputEvent) -> AsyncIterable[OutputEvent]:
        # Pre-process: check for blocked content
        if isinstance(event, UserTurnEnded):
            user_text = " ".join(
                item.content for item in event.content if hasattr(item, "content")
            )
            if any(word in user_text.lower() for word in self._blocked_words):
                yield AgentSendText(text="I'm not able to discuss that topic.")
                return

        # Delegate to the inner LLM agent
        async for output in self._llm_agent.process(env, event):
            yield output

    async def cleanup(self) -> None:
        """Clean up resources. Called by VoiceAgentApp when the call ends."""
        await self._llm_agent.cleanup()
```

See the [guardrails_wrapper example](https://github.com/cartesia-ai/line/tree/main/examples/guardrails_wrapper) for a complete implementation with content filtering.
