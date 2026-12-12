"""
LlmAgent - An Agent implementation wrapping 100+ LLM providers via LiteLLM.

See README.md for examples and documentation.
"""

import asyncio
import inspect
import json
import time
import traceback
from typing import (
    Any,
    AsyncIterable,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
    Union,
    get_args,
)

from loguru import logger

from line.agent import AgentCallable, TurnEnv
from line.events import (
    AgentHandedOff,
    AgentSendText,
    AgentTextSent,
    AgentToolCalled,
    AgentToolReturned,
    CallEnded,
    CallStarted,
    CustomHistoryEntry,
    HistoryEvent,
    InputEvent,
    LogMetric,
    OutputEvent,
    UserTextSent,
)
from line.llm_agent.background_queue import BackgroundQueue
from line.llm_agent.config import LlmConfig, _merge_configs, _normalize_config
from line.llm_agent.history import _HISTORY_EVENT_TYPES, History
from line.llm_agent.provider import (
    LlmProvider,
    Message,
    ToolCall,
    _get_model_config,
    parse_model_id,
)
from line.llm_agent.tools.system import WebSearchTool
from line.llm_agent.tools.utils import (
    ClassTool,
    FunctionTool,
    ToolEnv,
    ToolType,
    _merge_tools,
    _normalize_tools,
)

T = TypeVar("T")

# Concrete OutputEvent types for isinstance checks (OutputEvent itself is a Union).
_OUTPUT_EVENT_TYPES: Tuple[type, ...] = get_args(OutputEvent)


_BackgroundEvent = Union[OutputEvent, Tuple[AgentToolCalled, AgentToolReturned]]

_PENDING_TOOL_RESULT = {
    "status": "in_progress",
    "message": "Executing the task in the background. Result will be reported later.",
}

# Type alias for tools that can be passed to LlmAgent.
# Plain callables are automatically wrapped via the @tool decorator.
ToolSpec = Union[FunctionTool, WebSearchTool, ClassTool, Callable]


class LlmAgent:
    """
    Agent wrapping LLM providers via LiteLLM with tool calling support.

    Supports loopback, passthrough, and handoff tool paradigms.
    Also supports web search via native LLM capabilities or fallback to DuckDuckGo.

    See README.md for examples.
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str],
        tools: Optional[List[ToolSpec]] = None,
        config: Optional[LlmConfig] = None,
        max_tool_iterations: int = 10,
        backend: Optional[str] = None,
    ):
        if not api_key:
            raise ValueError("Missing API key in LLmAgent initialization")

        model_id = parse_model_id(model)
        model_config = _get_model_config(model_id, backend=backend)

        # Resolve the base config to insert default values for any _UNSET sentinels.
        effective_config = _normalize_config(config or LlmConfig())
        if (
            effective_config.reasoning_effort is not None
            and effective_config.reasoning_effort != "none"
            and not model_config.supports_reasoning_effort
        ):
            raise ValueError(
                f"Model {str(model_id)} does not support reasoning_effort. "
                "Remove reasoning_effort from your LlmConfig or use a model that supports it."
            )

        self._model_id = model_id
        self._api_key = api_key
        self._config = effective_config
        self._max_tool_iterations = max_tool_iterations

        self._tools: List[ToolSpec] = list(tools or [])
        effective_tools, web_search_options = _normalize_tools(self._tools, model_id=model_id)

        # The provider is intentionally NOT seeded with the agent's tools: the
        # agent passes the fully-resolved tool list to every chat()/warmup(), so a
        # stored copy would be redundant — and would re-merge tools the agent has
        # dropped for the turn (e.g. a windowed-out voicemail tool).
        self._llm = LlmProvider(
            model=str(model_id),
            api_key=api_key,
            config=effective_config,
            tools=[],
            backend=backend,
        )

        # Counts user-driven response turns so tools with a finite `active_turns`
        # can be dropped once the conversation is "deemed started".
        self._user_turns_seen = 0

        self._introduction_sent = False
        self.history = History()
        self._handoff_target: Optional[AgentCallable] = None  # Normalized process function
        # Queue for events from backgrounded tools that need to trigger loopback
        self._background_event_queue: BackgroundQueue[_BackgroundEvent] = BackgroundQueue()
        # Cache for thought signatures (Gemini 3+ models)
        # Maps tool_call_id -> thought_signature
        self._tool_signatures: Dict[str, str] = {}

        tool_names = [t.name for t in effective_tools] + (["web_search"] if web_search_options else [])
        logger.info(f"LlmAgent initialized with model={self._model_id}, tools={tool_names}")

    def _get_background_event_queue(self) -> "BackgroundQueue[_BackgroundEvent]":
        return self._background_event_queue

    def set_tools(self, tools: List[ToolSpec]) -> None:
        """Replace the agent's tools with a new list.

        Only updates the agent's own list; the resolved tools are passed to the
        provider per call, so there's no provider-side copy to keep in sync.
        """
        self._tools = tools

    def set_config(self, config: LlmConfig) -> None:
        """Replace the agent's config."""
        self._config = _normalize_config(config)

    async def process(
        self,
        env: TurnEnv,
        event: InputEvent,
        *,
        config: Optional[LlmConfig] = None,
        tools: Optional[List[ToolSpec]] = None,
        context: Union[str, List[HistoryEvent], None] = None,
        history: Optional[List[HistoryEvent]] = None,
    ) -> AsyncIterable[OutputEvent]:
        """Process an input event and yield output events.

        Args:
            env: The turn environment.
            event: The input event to process.
            config: Optional LlmConfig to merge with self._config for this #process invocation
            tools: Optional tools to use for this #process invocation. Tools with matching names replace
                those in self._tools; other tools from self._tools are preserved.
            context: Extra context for this #process invocation only. If a string, converted to a
                system CustomHistoryEntry. If a list of HistoryEvents, used as-is.
                Appended to the end of history for message building. Not persisted.
            history: Override the managed history for this #process invocation only. When provided,
                _build_messages uses this list instead of self.history. The managed
                self.history still receives _set_input and _append_local as usual.

        Raises:
            TypeError: If config, tools, context, or history have invalid types.
        """
        async for output in self._process_impl(
            env, event, config=config, tools=tools, context=context, history=history
        ):
            yield _set_responding_to(output, event.event_id)

    async def _process_impl(
        self,
        env: TurnEnv,
        event: InputEvent,
        *,
        config: Optional[LlmConfig] = None,
        tools: Optional[List[ToolSpec]] = None,
        context: Union[str, List[HistoryEvent], None] = None,
        history: Optional[List[HistoryEvent]] = None,
    ) -> AsyncIterable[OutputEvent]:
        """Internal implementation of process(). All yielded events are stamped
        with responding_to by the process() wrapper."""
        turn_start_time = time.perf_counter()

        self._validate_config(config)
        self._validate_tools(tools)
        self._validate_context(context)
        self._validate_history(history)

        # Track the event_id of the triggering input event
        # The triggering event is the last element in event.history
        current_event_id = event.history[-1].event_id if event.history else ""
        self.history._set_input(event.history or [], current_event_id)

        # Compute effective config and tools for this #process invocation
        effective_config = _merge_configs(self._config, config) if config else self._config
        effective_tools = _merge_tools(self._tools, tools)

        # If handoff is active, call the handed-off process function
        if self._handoff_target is not None:
            async for output in self._handoff_target(env, event):
                self.history._append_local(output)
                yield output
            # Keep turn timing consistent across all process paths, including handoffs.
            yield LogMetric(name="agent_turn_ms", value=(time.perf_counter() - turn_start_time) * 1000)
            return

        # Handle CallStarted
        if isinstance(event, CallStarted):
            # Reset per-call turn state so tool-removal windows (active_turns) start
            # fresh — a reused LlmAgent instance otherwise carries the count over and
            # would drop windowed tools on the next call's opening turn.
            self._user_turns_seen = 0
            warmup_task = asyncio.create_task(
                self._llm.warmup(config=effective_config, tools=effective_tools)
            )
            if effective_config.introduction and not self._introduction_sent:
                output = AgentSendText(text=effective_config.introduction)
                self.history._append_local(output)
                self._introduction_sent = True
                yield output
            yield LogMetric(name="agent_turn_ms", value=(time.perf_counter() - turn_start_time) * 1000)
            try:
                await warmup_task
            except asyncio.CancelledError:
                raise  # Warmup task continues as a separate asyncio.Task
            except Exception as e:
                logger.warning(f"Provider warmup failed: {e}")
            return

        # Handle CallEnded
        if isinstance(event, CallEnded):
            await self.cleanup()
            yield LogMetric(name="agent_turn_ms", value=(time.perf_counter() - turn_start_time) * 1000)
            return

        # A non-handoff, non-lifecycle event drives an agent response turn. Count
        # it, then drop any tool whose `active_turns` window has closed so the LM
        # can no longer call it once the conversation is "deemed started". This is
        # the single source of truth — the provider isn't seeded with tools, so the
        # filtered list here is exactly what's sent (no per-turn mutation needed).
        self._user_turns_seen += 1
        effective_tools = [t for t in _merge_tools(self._tools, tools) if not self._tool_window_closed(t)]

        async for output in self._generate_response(
            env, event, effective_tools, effective_config, context=context, history=history
        ):
            yield output

        yield LogMetric(name="agent_turn_ms", value=(time.perf_counter() - turn_start_time) * 1000)

    async def _generate_response(
        self,
        env: TurnEnv,
        event: InputEvent,
        tool_specs: List[ToolSpec],
        config: LlmConfig,
        *,
        context: Union[str, List[HistoryEvent], None] = None,
        history: Optional[List[HistoryEvent]] = None,
    ) -> AsyncIterable[OutputEvent]:
        """Generate a response using the LLM.

        Args:
            env: The turn environment.
            event: The input event to process.
            tool_specs: ToolSpecs to use for the current #process invocation
            config: The effective LlmConfig for the current #process invocation
            context: Extra context to append to history for the current #process invocation only.
            history: Override history for the current #process invocation only.
        """
        tools, web_search_options = _normalize_tools(tool_specs, model_id=self._model_id)
        tool_map: Dict[str, FunctionTool] = {t.name: t for t in tools}

        should_generate = True
        # Tool results trigger generation; dropping later background text keeps message ordering simple.
        tool_result_seen = False
        # Ids this turn's tools are dispatched under. None is speech from a turn with no event id.
        turn_event_ids = {event.event_id or None}

        # Timing metrics - measured from start of _generate_response, emitted once
        response_start_time = time.perf_counter()
        first_chunk_logged = False
        first_text_logged = False

        for _iteration in range(self._max_tool_iterations):
            # ==== LOOPBACK MANAGMENT ==== #
            queue = self._get_background_event_queue()
            while True:
                if should_generate:
                    # A reply is due: drain ready items without waiting.
                    item = queue.get_nowait()
                else:
                    # Otherwise wait for work. Speech passes through; a result makes a reply due.
                    item = await queue.get()
                if item is None:
                    break
                if isinstance(item, AgentSendText):
                    # Holding speech is valid only before any tool result in its originating turn.
                    reason = None
                    if item.responding_to not in turn_event_ids:
                        reason = "caller_turn_changed"
                    elif tool_result_seen:
                        reason = "tool_result_already_received"
                    if reason:
                        logger.info(
                            "Dropping background AgentSendText: {} (responding_to={}, current_turn={})",
                            reason,
                            item.responding_to,
                            event.event_id,
                        )
                        continue
                if isinstance(item, _OUTPUT_EVENT_TYPES):
                    self.history._append_local(item)
                    tool_result_seen = tool_result_seen or isinstance(item, AgentToolReturned)
                    yield item
                    continue

                called_evt, returned_evt = self._anchor_background_pair(item)
                tool_result_seen = True
                yield called_evt
                yield returned_evt
                should_generate = True

            if not should_generate:
                break

            should_generate = False
            # ==== END LOOPBACK MANAGMENT ==== #

            # ==== GENERATION CALL ==== #
            messages = await self._build_messages(context=context, history=history)

            tool_calls_dict: Dict[str, ToolCall] = {}

            # Build kwargs for LLM chat, including web_search_options if available
            chat_kwargs: Dict[str, Any] = {}
            if web_search_options:
                chat_kwargs["web_search_options"] = web_search_options

            stream = self._llm.chat(
                messages,
                tools or None,
                config=config,
                **chat_kwargs,
            )
            async for chunk in stream:
                # Track time to first chunk (text or tool call)
                if not first_chunk_logged and (chunk.text or chunk.tool_calls):
                    first_chunk_ms = (time.perf_counter() - response_start_time) * 1000
                    logger.info(f"Time to first chunk: {first_chunk_ms:.2f}ms")
                    yield LogMetric(name="llm_first_chunk_ms", value=first_chunk_ms)
                    first_chunk_logged = True

                if chunk.text:
                    output = AgentSendText(text=chunk.text)
                    self.history._append_local(output)

                    # Track time to first text
                    if not first_text_logged:
                        first_text_ms = (time.perf_counter() - response_start_time) * 1000
                        logger.info(f"Time to first text: {first_text_ms:.2f}ms")
                        yield LogMetric(name="llm_first_text_ms", value=first_text_ms)
                        first_text_logged = True

                    yield output

                if chunk.tool_calls:
                    # Tool call streaming differs by provider:
                    # - OpenAI: sends args incrementally ("{\"ci", "ty\":", "\"Tokyo\"}")
                    # - Anthropic: incremental chunks like OpenAI
                    # - Gemini: sends complete args each chunk ("{\"city\":\"Tokyo\"}")
                    # Provider handles accumulation; we just replace with latest version.
                    for tc in chunk.tool_calls:
                        tool_calls_dict[tc.id] = tc
            # ==== END GENERATION CALL ==== #

            # ==== TOOL CALLS ==== #
            # Store thought signatures for Gemini 3+ models before processing
            for tc in tool_calls_dict.values():
                if tc.thought_signature:
                    self._tool_signatures[tc.id] = tc.thought_signature

            ctx = ToolEnv(turn_env=env)

            # Track before tool calls are processed so backgrounded tools can reference the triggering event
            triggering_event_id = event.event_id
            turn_event_ids.add(triggering_event_id or None)

            for tc in tool_calls_dict.values():
                if not tc.is_complete:
                    continue

                tool = tool_map.get(tc.name)
                if not tool:
                    logger.warning(f"Unknown tool: {tc.name}")
                    continue

                tool_args = json.loads(tc.arguments) if tc.arguments else {}

                normalized_func = _normalize_to_async_gen(tool.func)

                # For backgrounded tools, we emit AgentToolCalled/AgentToolReturned pairs
                # inside _execute_backgroundable_tool, not here
                if tool.tool_type == ToolType.GENERAL and tool.is_background:
                    # Backgroundable tool: run in a shielded task that survives cancellation
                    # Raw values feed the next completion as call/result pairs.
                    self._execute_backgroundable_tool(
                        normalized_func, ctx, tool_args, tc.id, tc.name, triggering_event_id
                    )
                    continue

                if tool.tool_type == ToolType.GENERAL:
                    # Branch per yielded value:
                    #   - OutputEvent → emit directly to the user (passthrough)
                    #   - raw value  → wrap as a synthetic tool result and trigger loopback
                    n = 0
                    yielded_raw = False
                    closed = False
                    try:
                        try:
                            async for value in normalized_func(ctx, **tool_args):
                                if isinstance(value, _OUTPUT_EVENT_TYPES):
                                    self.history._append_local(value)
                                    yield value
                                else:
                                    yielded_raw = True
                                    should_generate = True
                                    call_id = f"{tc.id}-{n}"
                                    tool_called_output, tool_returned_output = _construct_tool_events(
                                        call_id, tc.name, tool_args, value
                                    )
                                    self.history._append_local(tool_called_output)
                                    self.history._append_local(tool_returned_output)
                                    yield tool_called_output
                                    yield tool_returned_output
                                    n += 1
                        except Exception as e:
                            # Use negative limit to show last 10 frames (most relevant)
                            logger.error(
                                f'Error in Tool Call to "{tc.name}":\n{traceback.format_exc(limit=-10)}'
                            )
                            tool_called_output, tool_returned_output = _construct_tool_events(
                                f"{tc.id}-{n}", tc.name, tool_args, f"error: {e}"
                            )
                            self.history._append_local(tool_called_output)
                            self.history._append_local(tool_returned_output)
                            yield tool_called_output
                            yield tool_returned_output
                            yielded_raw = True
                            should_generate = True

                        # If the tool yielded only OutputEvents (or nothing at all), close out the
                        # LLM-issued tool_call_id with a success pair so the LLM has a tool result anchor.
                        if not yielded_raw:
                            tool_called_output, tool_returned_output = _construct_tool_events(
                                tc.id, tc.name, tool_args, "success"
                            )
                            self.history._append_local(tool_called_output)
                            self.history._append_local(tool_returned_output)
                            yield tool_called_output
                            yield tool_returned_output
                        closed = True
                    finally:
                        if not closed and not yielded_raw:
                            # CancelledError before any tool result was produced — record a
                            # cancelled pair in history so the LLM doesn't see an orphan call.
                            self.history._append_local(
                                AgentToolCalled(
                                    tool_call_id=tc.id,
                                    tool_name=tc.name,
                                    tool_args=tool_args,
                                )
                            )
                            self.history._append_local(
                                AgentToolReturned(
                                    tool_call_id=tc.id,
                                    tool_name=tc.name,
                                    tool_args=tool_args,
                                    result="cancelled",
                                )
                            )

                elif tool.tool_type == ToolType.HANDOFF:
                    # Emit AgentToolCalled before executing
                    tool_called_output = AgentToolCalled(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        tool_args=tool_args,
                    )
                    self.history._append_local(tool_called_output)
                    yield tool_called_output

                    # AgentHandedOff input event is passed to the handoff target to execute the tool
                    handed_off_event = AgentHandedOff()
                    event = AgentHandedOff(
                        history=event.history + [handed_off_event],
                        **{k: v for k, v in handed_off_event.model_dump().items() if k != "history"},
                    )
                    self.history._append_local(event)
                    tool_returned = False
                    try:
                        async for item in normalized_func(ctx, **tool_args, event=event):
                            self.history._append_local(item)
                            yield item
                        # Emit AgentToolReturned after successful completion
                        tool_returned_output = AgentToolReturned(
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            tool_args=tool_args,
                            result="success",
                        )
                        self.history._append_local(tool_returned_output)
                        tool_returned = True
                        yield tool_returned_output

                        # Format the handoff target to be called on all future events
                        # Use default args to bind loop variables
                        def handoff_target(
                            env: TurnEnv,
                            event: InputEvent,
                            _tool_args=tool_args,
                            _normalized_func=normalized_func,
                        ) -> AsyncIterable[OutputEvent]:
                            tool_env = ToolEnv(turn_env=env)
                            return _normalized_func(tool_env, **_tool_args.copy(), event=event)

                        self._handoff_target = handoff_target
                    except Exception as e:
                        # Use negative limit to show last 10 frames (most relevant)
                        logger.error(f'Error in Tool Call to "{tc.name}":\n{traceback.format_exc(limit=-10)}')
                        # Emit AgentToolReturned with error
                        tool_returned_output = AgentToolReturned(
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            tool_args=tool_args,
                            result=f"error: {e}",
                        )
                        self.history._append_local(tool_returned_output)
                        tool_returned = True
                        yield tool_returned_output
                    finally:
                        if not tool_returned:
                            # CancelledError (BaseException) - ensure history stays consistent
                            self.history._append_local(
                                AgentToolReturned(
                                    tool_call_id=tc.id,
                                    tool_name=tc.name,
                                    tool_args=tool_args,
                                    result="cancelled",
                                )
                            )

                # Foreground tools always record a result before queue consumption resumes.
                tool_result_seen = True

            # ==== END TOOL CALLS ==== #

            if not (should_generate or self._get_background_event_queue().is_active):
                break

    async def _build_messages(
        self,
        *,
        context: Union[str, List[HistoryEvent], None] = None,
        history: Optional[List[HistoryEvent]] = None,
    ) -> List[Message]:
        """Build LLM messages from conversation history.

        Uses self.history to get the merged history, then converts to LLM messages.

        The full_history contains HistoryEvent items:
        - InputEvent for events from input_history (matchable OutputEvents converted to InputEvent
          counterparts)
        - AgentToolCalled/AgentToolReturned for tool interactions from local_history
        - CustomHistoryEntry for injected history entries from local_history

        Args:
            context: Extra context to append to history for this call only.
                If a string, converted to a system CustomHistoryEntry.
                If a list of HistoryEvents, appended as-is.
            history: Override the managed history for this call only.
        """
        if history is not None:
            full_history = list(history)
        else:
            full_history = list(self.history)

        if context is not None:
            if isinstance(context, str):
                full_history.append(CustomHistoryEntry(content=context))
            else:
                full_history.extend(context)

        # First pass: collect all tool_call_ids that have matching AgentToolReturned
        returned_tool_call_ids: Set[str] = set()
        for event in full_history:
            if isinstance(event, AgentToolReturned):
                returned_tool_call_ids.add(event.tool_call_id)

        messages = []
        for event in full_history:
            # Handle InputEvent types
            if isinstance(event, UserTextSent):
                messages.append(Message(role="user", content=event.content or ""))
            elif isinstance(event, AgentTextSent):
                messages.append(Message(role="assistant", content=event.content or ""))
            # Handle CustomHistoryEntry (injected history entries)
            elif isinstance(event, CustomHistoryEntry):
                # Don't filter - could create invalid message sequences
                messages.append(Message(role=event.role, content=event.content))
            # Handle tool events from local_history
            elif isinstance(event, AgentToolCalled):
                # Look up thought_signature from cache (for Gemini 3+ models)
                # The tool_call_id may have a suffix like "-0", "-1" for streaming tools
                # Try exact match first, then try base ID without suffix
                thought_sig = self._tool_signatures.get(event.tool_call_id)
                if not thought_sig and "-" in event.tool_call_id:
                    base_id = event.tool_call_id.rsplit("-", 1)[0]
                    thought_sig = self._tool_signatures.get(base_id)

                messages.append(
                    Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ToolCall(
                                id=event.tool_call_id,
                                name=event.tool_name,
                                arguments=json.dumps(event.tool_args),
                                thought_signature=thought_sig,
                            )
                        ],
                    )
                )

                # If this tool call doesn't have a matching result, add a pending result
                if event.tool_call_id not in returned_tool_call_ids:
                    messages.append(
                        Message(
                            role="tool",
                            content="pending",
                            tool_call_id=event.tool_call_id,
                            name=event.tool_name,
                        )
                    )
            elif isinstance(event, AgentToolReturned):
                messages.append(
                    Message(
                        role="tool",
                        content=json.dumps(event.result)
                        if not isinstance(event.result, str)
                        else event.result,
                        tool_call_id=event.tool_call_id,
                        name=event.tool_name,
                    )
                )
        return messages

    def _anchor_background_pair(
        self, pair: Tuple[AgentToolCalled, AgentToolReturned]
    ) -> Tuple[AgentToolCalled, AgentToolReturned]:
        """Append a drained background tool event pair to local history.

        History is appended at drain time rather than when the background tool
        yielded the result. A result can arrive while an LLM generation for the
        current turn is still in flight; appending at yield time would place the
        pair BEFORE the text that generation streams afterwards, so the merged
        history would end with the agent's own speech and the loopback reaction
        call would be skipped by the "conversation cannot end with assistant
        message" validation — silently dropping the tool result. Anchoring at
        drain time guarantees the pair is the last thing in history when the
        reaction LLM call that immediately follows builds its messages.

        Both appends happen synchronously before the events are yielded
        downstream, so a cancellation delivered at the yield cannot leave a
        dequeued pair missing from history.

        Args:
            pair: The (AgentToolCalled, AgentToolReturned) pair popped from the
                background event queue.

        Returns:
            The same pair, for convenient unpacking at the call site.
        """
        called_evt, returned_evt = pair
        self.history._append_local(called_evt)
        self.history._append_local(returned_evt)
        return pair

    def _execute_backgroundable_tool(
        self,
        normalized_func: Callable[..., AsyncIterable[Any]],
        ctx: ToolEnv,
        tool_args: Dict[str, Any],
        tc_id: str,
        tc_name: str,
        triggering_event_id: str,
    ) -> None:
        """Execute a backgroundable tool via the background queue.

        The call is recorded in history right away with an in_progress result, so later
        completions know it is running. That record triggers no completion and is not yielded.

        OutputEvents pass through to the caller without triggering a completion.
        Each raw value yielded by the tool produces a pair of:
        - AgentToolCalled with tool_call_id = "{tc_id}-{n}"
        - AgentToolReturned with the same tool_call_id

        The source is subscribed to the background queue, which shields it
        from cancellation. Events are only queued here — they enter local
        history when a generation loop drains them (see
        _anchor_background_pair), so they land after anything the agent
        streamed while the result was waiting in the queue.

        responding_to is set to the triggering_event_id (captured at subscription
        time) so background results reference the event that originally triggered
        the tool, not whatever event happens to be processing when results are drained.
        """

        pending_called, pending_returned = _construct_tool_events(
            tc_id, tc_name, tool_args, dict(_PENDING_TOOL_RESULT)
        )
        self.history._append_local(pending_called)
        self.history._append_local(pending_returned)

        async def generate_events() -> AsyncIterable[_BackgroundEvent]:
            n = 0
            try:
                async for value in normalized_func(ctx, **tool_args):
                    if isinstance(value, _OUTPUT_EVENT_TYPES):
                        yield _set_responding_to(value, triggering_event_id)
                        continue
                    call_id = f"{tc_id}-{n}"
                    called, returned = _construct_tool_events(call_id, tc_name, tool_args, value)
                    called.responding_to = triggering_event_id
                    returned.responding_to = triggering_event_id
                    yield (called, returned)
                    n += 1
                if n == 0:
                    # A tool that only speaks has no result to report, so close its in_progress record.
                    pending_returned.result = "success"
            except Exception as e:
                logger.error(f"Error in Tool Call {tc_name}: {e}\n{traceback.format_exc(limit=-10)}")
                called, returned = _construct_tool_events(f"{tc_id}-{n}", tc_name, tool_args, f"error: {e}")
                called.responding_to = triggering_event_id
                returned.responding_to = triggering_event_id
                yield (called, returned)

        self._get_background_event_queue().subscribe(generate_events())

    async def cleanup(self) -> None:
        """Clean up resources."""
        self._handoff_target = None
        await self._get_background_event_queue().wait()
        await self._llm.aclose()

    def _tool_window_closed(self, tool: Any) -> bool:
        """Whether *tool*'s ``active_turns`` window has elapsed.

        A tool (e.g. ``voicemail(active_turns=2)``) is dropped once more user turns
        have been seen than its ``active_turns``. Tools without an ``active_turns``
        (plain FunctionTools, callables, or ``active_turns=None``) are never dropped.
        """
        active_turns = getattr(tool, "active_turns", None)
        return active_turns is not None and self._user_turns_seen > active_turns

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_config(config: Optional[LlmConfig]) -> None:
        """Validate the config argument passed to process().

        Raises TypeError if config is not None or an LlmConfig instance.
        """
        if config is not None and not isinstance(config, LlmConfig):
            raise TypeError(f"config must be an LlmConfig instance, got {type(config).__name__}")

    @staticmethod
    def _validate_tools(tools: Optional[List[ToolSpec]]) -> None:
        """Validate the tools argument passed to process().

        Raises TypeError if tools is not None, not a list, or contains invalid items.
        """
        if tools is not None:
            if not isinstance(tools, list):
                raise TypeError(f"tools must be a list, got {type(tools).__name__}")
            for i, tool in enumerate(tools):
                if not (isinstance(tool, (FunctionTool, WebSearchTool, ClassTool)) or callable(tool)):
                    raise TypeError(
                        f"tools[{i}] must be a FunctionTool, WebSearchTool, a built-in ClassTool "
                        f"(end_call/transfer_call/voicemail/knowledge_base), or callable, "
                        f"got {type(tool).__name__}"
                    )

    @staticmethod
    def _validate_context(context: Union[str, List[HistoryEvent], None]) -> None:
        """Validate the context argument passed to process().

        Raises TypeError if context is not None, a string, or a list of HistoryEvents.
        """
        if context is not None and not isinstance(context, str):
            if not isinstance(context, list):
                raise TypeError(
                    f"context must be a string, list of HistoryEvents, or None, got {type(context).__name__}"
                )
            for i, item in enumerate(context):
                if not isinstance(item, _HISTORY_EVENT_TYPES):
                    raise TypeError(
                        f"context[{i}] must be a HistoryEvent "
                        f"(e.g. UserTextSent, AgentTextSent, AgentToolCalled, CustomHistoryEntry), "
                        f"got {type(item).__name__}"
                    )

    @staticmethod
    def _validate_history(history: Optional[List[HistoryEvent]]) -> None:
        """Validate the history argument passed to process().

        Raises TypeError if history is not None, not a list, or contains non-HistoryEvent items.
        """
        if history is not None:
            if not isinstance(history, list):
                raise TypeError(f"history must be a list of HistoryEvents, got {type(history).__name__}")
            for i, item in enumerate(history):
                if not isinstance(item, _HISTORY_EVENT_TYPES):
                    raise TypeError(
                        f"history[{i}] must be a HistoryEvent "
                        f"(e.g. UserTextSent, AgentTextSent, AgentToolCalled, CustomHistoryEntry), "
                        f"got {type(item).__name__}"
                    )


async def _normalize_result(
    result: Union[AsyncIterable[T], Awaitable[T], T],
) -> AsyncIterable[T]:
    """Normalize any result type to an async iterable.

    Converts: AsyncIterable[T] | Awaitable[T] | T => AsyncIterable[T]
    """
    if inspect.iscoroutine(result) or inspect.isawaitable(result):
        yield await result  # type: ignore[misc]
    elif hasattr(result, "__aiter__"):
        async for item in result:  # type: ignore[union-attr]
            yield item
    else:
        yield result  # type: ignore[misc]


def _normalize_to_async_gen(
    func: Callable[..., Union[AsyncIterable[T], Awaitable[T], T]],
) -> Callable[..., AsyncIterable[T]]:
    """Wrap a function to always return an async generator.

    Converts: Callable[..., AsyncIterable[T] | Awaitable[T] | T] => Callable[..., AsyncIterable[T]]
    """

    async def wrapper(*args: Any, **kwargs: Any) -> AsyncIterable[T]:
        result = func(*args, **kwargs)
        async for item in _normalize_result(result):
            yield item

    return wrapper


def _construct_tool_events(
    tool_call_id: str,
    tool_name: str,
    tool_args: Dict[str, Any],
    result: Any,
) -> Tuple[AgentToolCalled, AgentToolReturned]:
    """Construct a pair of AgentToolCalled and AgentToolReturned events."""
    called = AgentToolCalled(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_args=tool_args,
    )
    returned = AgentToolReturned(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_args=tool_args,
        result=result,
    )
    return called, returned


def _set_responding_to(event: OutputEvent, event_id: str) -> OutputEvent:
    """Set responding_to on harness-facing events if not already set.

    Called at the process() yield boundary so the harness knows which input event
    triggered each output event. When event_id is empty string (e.g., no history available),
    responding_to is left unset. Skips events that already have responding_to set
    (e.g., from a custom agent or handed-off agent that set it explicitly).
    """
    if event_id and event.responding_to is None:
        event.responding_to = event_id
    return event
