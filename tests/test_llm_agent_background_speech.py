"""Background tool output reaches the caller without an extra LLM completion."""

import asyncio

from loguru import logger
import pytest
from test_llm_agent_llm_agent import collect_outputs, create_agent_with_mock

from line.agent import AgentEnv, TurnEnv
from line.events import AgentSendCustom, AgentSendText, AgentTextSent, AgentToolReturned, UserTextSent
from line.llm_agent import handoff_tool, loopback_tool
from line.llm_agent.provider import StreamChunk, ToolCall, _normalize_messages

pytestmark = [pytest.mark.anyio, pytest.mark.parametrize("anyio_backend", ["asyncio"])]


@pytest.fixture
def speech_logs():
    messages = []
    handler = logger.add(lambda message: messages.append(str(message)), format="{message}", level="INFO")
    try:
        yield messages
    finally:
        logger.remove(handler)


@pytest.mark.parametrize("interruptible", [True, False])
@pytest.mark.parametrize("separate_event_id", [False, True])
async def test_background_holding_phrase_precedes_result(
    interruptible: bool, separate_event_id: bool
) -> None:
    release = asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield AgentSendText(text="One second.", interruptible=interruptible)
        await release.wait()
        yield {"available": True}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="Available.")],
        ],
        tools=[lookup],
        max_tool_iterations=2,
    )
    user = UserTextSent(content="Check availability")
    event = user.model_copy(update={"history": [user]})
    if separate_event_id:
        event = UserTextSent(content=user.content, history=[user])
    outputs = []
    async for output in agent.process(TurnEnv(AgentEnv()), event):
        outputs.append(output)
        if isinstance(output, AgentSendText) and output.text == "One second.":
            assert output.interruptible is interruptible
            assert output.responding_to == event.event_id
            assert llm._call_count == 1
            assert not release.is_set()
            results = [e.result for e in agent.history if isinstance(e, AgentToolReturned)]
            assert len(results) == 1
            assert results[0]["status"] == "in_progress"
            release.set()

    assert release.is_set()
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [{"available": True}]
    assert llm._call_count == 2
    assert any(m.content == "One second." for m in llm._recorded_messages[1])
    assert _normalize_messages(llm._recorded_messages[1])[-1].role == "tool"


async def test_background_speech_only_does_not_use_completion_iterations() -> None:
    @loopback_tool(is_background=True)
    async def speak(ctx):
        for i in range(12):
            yield AgentSendText(text=f"Chunk {i}.")

    agent, llm = create_agent_with_mock(
        [[StreamChunk(tool_calls=[ToolCall(id="speak-1", name="speak", is_complete=True)])]],
        tools=[speak],
        max_tool_iterations=2,
    )
    user = UserTextSent(content="Speak")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == [f"Chunk {i}." for i in range(12)]
    assert not any(isinstance(o, AgentToolReturned) for o in outputs)
    assert [e.result for e in agent.history if isinstance(e, AgentToolReturned)] == ["success"]
    assert llm._call_count == 1


@pytest.mark.parametrize("fails", [False, True])
async def test_background_text_after_a_result_is_dropped(fails: bool, speech_logs) -> None:
    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield {"page": 1}
        yield AgentSendText(text="Checking the next page.")
        if fails:
            raise ValueError("lookup failed")
        yield {"page": 2}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="Lookup finished.")],
        ],
        tools=[lookup],
    )
    user = UserTextSent(content="Look up both pages")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    expected = "error: lookup failed" if fails else {"page": 2}
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [{"page": 1}, expected]
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == ["Lookup finished."]
    assert llm._call_count == 2
    assert any("tool_result_already_received" in message for message in speech_logs)
    assert all("Checking the next page." not in message for message in speech_logs)
    for messages in llm._recorded_messages[1:]:
        assert _normalize_messages(messages)[-1].role == "tool"
        assert not any(message.content == "Checking the next page." for message in messages)


async def test_background_result_after_holding_phrase_survives_interruption() -> None:
    release = asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield AgentSendText(text="One second.")
        await release.wait()
        yield {"day": "Friday"}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="I will check Saturday.")],
        ],
        tools=[lookup],
    )
    env = TurnEnv(AgentEnv())
    friday = UserTextSent(content="Anything Friday?")
    stream = agent.process(env, friday.model_copy(update={"history": [friday]}))
    async for output in stream:
        if isinstance(output, AgentSendText):
            break
    await stream.aclose()
    release.set()
    await asyncio.wait_for(agent._get_background_event_queue().wait(), timeout=5)

    saturday = UserTextSent(content="Actually Saturday.")
    outputs = await collect_outputs(
        agent,
        env,
        saturday.model_copy(update={"history": [friday, AgentTextSent(content="One second."), saturday]}),
    )
    result = next(o for o in outputs if isinstance(o, AgentToolReturned))
    assert result.responding_to == friday.event_id
    messages = _normalize_messages(llm._recorded_messages[-1])
    assert messages[-1].role == "tool"
    assert messages[-3].content == saturday.content


@pytest.mark.parametrize("first_turn_has_id", [True, False])
async def test_holding_phrase_queued_after_an_interruption_is_dropped(
    first_turn_has_id: bool, speech_logs
) -> None:
    started, speak, queued, release = (asyncio.Event() for _ in range(4))

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        started.set()
        await speak.wait()
        yield AgentSendText(text="One second.")
        queued.set()
        await release.wait()
        yield {"day": "Friday"}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="I will check Saturday.")],
            [StreamChunk(text="The Friday result arrived.")],
        ],
        tools=[lookup],
    )
    env = TurnEnv(AgentEnv())
    friday = UserTextSent(content="Anything Friday?")
    if not first_turn_has_id:
        friday = friday.model_copy(update={"event_id": ""})
    first = asyncio.create_task(collect_outputs(agent, env, friday.model_copy(update={"history": [friday]})))
    await asyncio.wait_for(started.wait(), timeout=5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    speak.set()
    await asyncio.wait_for(queued.wait(), timeout=5)

    saturday = UserTextSent(content="Actually Saturday.")
    outputs = []
    async for output in agent.process(env, saturday.model_copy(update={"history": [friday, saturday]})):
        outputs.append(output)
        if isinstance(output, AgentSendText) and output.text == "I will check Saturday.":
            messages = _normalize_messages(llm._recorded_messages[1])
            assert messages is not None
            assert any(m.content == saturday.content for m in messages)
            assert not any(m.content == "One second." for m in messages)
            release.set()
    assert release.is_set()
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == [
        "I will check Saturday.",
        "The Friday result arrived.",
    ]
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [{"day": "Friday"}]
    drop = next(message for message in speech_logs if "Dropping background AgentSendText" in message)
    assert "caller_turn_changed" in drop
    assert f"responding_to={friday.event_id or None}" in drop
    assert f"current_turn={saturday.event_id}" in drop
    assert "One second." not in drop


async def test_background_custom_event_does_not_enter_model_history() -> None:
    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield AgentSendCustom(metadata={"status": "started"})
        yield {"available": True}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="Available.")],
        ],
        tools=[lookup],
    )
    user = UserTextSent(content="Look it up")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    assert len([o for o in outputs if isinstance(o, AgentSendCustom)]) == 1
    assert _normalize_messages(llm._recorded_messages[-1])[-1].role == "tool"


@pytest.mark.parametrize("outcome", ["result", "error", "empty"])
async def test_background_speech_does_not_suppress_a_foreground_result(outcome: str, speech_logs) -> None:
    speech_queued = asyncio.Event()

    @loopback_tool(is_background=True)
    async def speak(ctx):
        yield AgentSendText(text="One second.")
        speech_queued.set()

    @loopback_tool
    async def lookup(ctx):
        await speech_queued.wait()
        if outcome == "error":
            raise ValueError("lookup failed")
        if outcome == "result":
            yield "available"

    agent, llm = create_agent_with_mock(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCall(id="speech-1", name="speak", is_complete=True),
                        ToolCall(id="lookup-1", name="lookup", is_complete=True),
                    ]
                )
            ],
            [StreamChunk(text="Available.")],
        ],
        tools=[speak, lookup],
    )
    user = UserTextSent(content="Look it up")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    if outcome == "empty":
        assert llm._call_count == 1
        assert not any(isinstance(o, AgentSendText) for o in outputs)
    else:
        assert _normalize_messages(llm._recorded_messages[1])[-1].role == "tool"
        assert [o.text for o in outputs if isinstance(o, AgentSendText)] == ["Available."]
    assert any("tool_result_already_received" in message for message in speech_logs)
    assert not any(isinstance(e, AgentSendText) and e.text == "One second." for e in agent.history)


async def test_background_text_is_dropped_after_a_reply_to_another_tool_result(speech_logs) -> None:
    replied = asyncio.Event()

    @loopback_tool(is_background=True)
    async def fast(ctx):
        return "first result"

    @loopback_tool(is_background=True)
    async def slow(ctx):
        await replied.wait()
        yield AgentSendText(text="Still checking.")
        yield "second result"

    agent, llm = create_agent_with_mock(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCall(id="fast-1", name="fast", is_complete=True),
                        ToolCall(id="slow-1", name="slow", is_complete=True),
                    ]
                )
            ],
            [StreamChunk(text="First result received.")],
            [StreamChunk(text="Second result received.")],
        ],
        tools=[fast, slow],
    )
    user = UserTextSent(content="Run both lookups")
    outputs = []
    async for output in agent.process(TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]})):
        outputs.append(output)
        if isinstance(output, AgentSendText) and output.text == "First result received.":
            replied.set()
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == [
        "First result received.",
        "Second result received.",
    ]
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [
        "first result",
        "second result",
    ]
    assert llm._call_count == 3
    assert any("tool_result_already_received" in message for message in speech_logs)
    for messages in llm._recorded_messages[1:]:
        assert _normalize_messages(messages)[-1].role == "tool"
        assert not any(message.content == "Still checking." for message in messages)


@pytest.mark.parametrize("custom_events", [False, True])
async def test_buffered_background_results_share_one_completion(custom_events: bool) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @loopback_tool(is_background=True)
    async def pages(ctx):
        started.set()
        await release.wait()
        for page in range(5):
            yield {"page": page}
            if custom_events:
                yield AgentSendCustom(metadata={"page": page})

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="pages-1", name="pages", is_complete=True)])],
            [StreamChunk(text="All five pages arrived.")],
        ],
        tools=[pages],
        max_tool_iterations=2,
    )
    env = TurnEnv(AgentEnv())
    first = UserTextSent(content="Look up all pages")
    task = asyncio.create_task(collect_outputs(agent, env, first.model_copy(update={"history": [first]})))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await asyncio.wait_for(agent._get_background_event_queue().wait(), timeout=5)
    second = UserTextSent(content="Anything yet?")
    outputs = await collect_outputs(agent, env, second.model_copy(update={"history": [first, second]}))
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [{"page": i} for i in range(5)]
    assert llm._call_count == 2
    assert not agent._get_background_event_queue().is_active
    if custom_events:
        assert [o.metadata for o in outputs if isinstance(o, AgentSendCustom)] == [
            {"page": i} for i in range(5)
        ]
        assert outputs.index(next(o for o in outputs if isinstance(o, AgentSendText))) > outputs.index(
            next(o for o in reversed(outputs) if isinstance(o, AgentSendCustom))
        )


async def test_iteration_cap_does_not_wait_for_background_work() -> None:
    release = asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield AgentSendText(text="One second.")
        await release.wait()
        yield "done"

    agent, llm = create_agent_with_mock(
        [[StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])]],
        tools=[lookup],
        max_tool_iterations=1,
    )
    user = UserTextSent(content="Look it up")
    try:
        outputs = await asyncio.wait_for(
            collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]})),
            timeout=1,
        )
        assert not any(isinstance(o, AgentSendText) for o in outputs)
        assert not any(isinstance(o, AgentToolReturned) for o in outputs)
        assert llm._call_count == 1
    finally:
        release.set()
        await agent.cleanup()


async def test_iteration_limit_leaves_results_for_the_next_turn_and_drops_speech() -> None:
    replied = asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield {"page": 1}
        await replied.wait()
        yield AgentSendText(text="Checking the next page.")
        yield {"page": 2}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="First page received.")],
            [StreamChunk(text="Second page received.")],
        ],
        tools=[lookup],
        max_tool_iterations=2,
    )
    env = TurnEnv(AgentEnv())
    first = UserTextSent(content="Look up both pages")
    outputs = []
    async for output in agent.process(env, first.model_copy(update={"history": [first]})):
        outputs.append(output)
        if isinstance(output, AgentSendText):
            replied.set()
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [{"page": 1}]
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == ["First page received."]
    assert llm._call_count == 2
    await asyncio.wait_for(agent._get_background_event_queue().wait(), timeout=5)

    second = UserTextSent(content="Any more results?")
    outputs = await collect_outputs(agent, env, second.model_copy(update={"history": [first, second]}))
    assert [o.result for o in outputs if isinstance(o, AgentToolReturned)] == [{"page": 2}]
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == ["Second page received."]
    assert llm._call_count == 3


async def test_background_speech_after_a_handoff_result_is_dropped(speech_logs) -> None:
    handed_off = asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        await handed_off.wait()
        yield AgentSendText(text="One second.")

    @handoff_tool
    async def transfer(ctx, event):
        """Transfer the call."""
        handed_off.set()
        yield AgentSendText(text="Transferring you now.")

    agent, _ = create_agent_with_mock(
        [
            [
                StreamChunk(
                    tool_calls=[
                        ToolCall(id="lookup-1", name="lookup", is_complete=True),
                        ToolCall(id="transfer-1", name="transfer", is_complete=True),
                    ]
                )
            ]
        ],
        tools=[lookup, transfer],
    )
    user = UserTextSent(content="Look it up, then transfer me")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == [
        "Transferring you now.",
    ]
    assert any("tool_result_already_received" in message for message in speech_logs)
    assert not any("caller_turn_changed" in message for message in speech_logs)


async def test_background_speech_is_delivered_when_the_turn_has_no_event_id() -> None:
    @loopback_tool(is_background=True)
    async def lookup(ctx):
        yield AgentSendText(text="One second.")

    agent, _ = create_agent_with_mock(
        [[StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])]],
        tools=[lookup],
    )
    user = UserTextSent(content="Look it up", event_id="")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    assert [o.text for o in outputs if isinstance(o, AgentSendText)] == ["One second."]
