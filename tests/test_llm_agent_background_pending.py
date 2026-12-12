"""A background call is recorded as in progress at dispatch, so later completions see it."""

import asyncio
import json

import pytest
from test_llm_agent_llm_agent import collect_outputs, create_agent_with_mock

from line.agent import AgentEnv, TurnEnv
from line.events import (
    AgentSendText,
    AgentTextSent,
    AgentToolCalled,
    AgentToolReturned,
    UserTextSent,
    UserTurnEnded,
    UserTurnStarted,
)
from line.llm_agent import loopback_tool
from line.llm_agent.provider import StreamChunk, ToolCall, _normalize_messages

pytestmark = [pytest.mark.anyio, pytest.mark.parametrize("anyio_backend", ["asyncio"])]

PENDING = {
    "status": "in_progress",
    "message": "Executing the task in the background. Result will be reported later.",
}


@pytest.mark.parametrize("fails", [False, True])
async def test_background_call_is_acknowledged_without_extra_generation(fails: bool) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        started.set()
        await release.wait()
        if fails:
            raise ValueError("lookup failed")
        return {"available": True}

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="Lookup finished.")],
        ],
        tools=[lookup],
    )
    user = UserTextSent(content="Check availability")
    task = asyncio.create_task(
        collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    assert [e.tool_call_id for e in agent.history if isinstance(e, AgentToolCalled)] == ["lookup-1"]
    assert [e.result for e in agent.history if isinstance(e, AgentToolReturned)] == [PENDING]
    assert llm._call_count == 1

    release.set()
    outputs = await asyncio.wait_for(task, timeout=5)
    expected = "error: lookup failed" if fails else {"available": True}
    results = [e for e in agent.history if isinstance(e, AgentToolReturned)]
    assert [(r.tool_call_id, r.result) for r in results] == [("lookup-1", PENDING), ("lookup-1-0", expected)]
    assert [o.tool_call_id for o in outputs if isinstance(o, AgentToolCalled)] == ["lookup-1-0"]
    assert llm._call_count == 2
    assert _normalize_messages(llm._recorded_messages[-1])[-1].role == "tool"


@pytest.mark.parametrize("override_history", [False, True])
async def test_pending_is_recorded_once_across_multiple_completions(override_history: bool) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx):
        started.set()
        await release.wait()
        return "done"

    agent, llm = create_agent_with_mock(
        [
            [StreamChunk(tool_calls=[ToolCall(id="lookup-1", name="lookup", is_complete=True)])],
            [StreamChunk(text="Still checking.")],
            [StreamChunk(text="Still checking.")],
            [StreamChunk(text="Done.")],
        ],
        tools=[lookup],
    )
    env = TurnEnv(AgentEnv())
    history = [UserTextSent(content="Look it up")]
    first = asyncio.create_task(
        collect_outputs(agent, env, history[-1].model_copy(update={"history": history.copy()}))
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    snapshot = list(agent.history)
    for _ in range(2):
        history.append(UserTextSent(content="Still checking?"))
        stream = agent.process(
            env,
            history[-1].model_copy(update={"history": history.copy()}),
            history=[*snapshot, history[-1]] if override_history else None,
        )
        async for output in stream:
            if isinstance(output, AgentSendText):
                break
        await stream.aclose()
        pending = [e for e in agent.history if isinstance(e, AgentToolReturned)]
        assert len(pending) == 1 and pending[0].result == PENDING
        messages = _normalize_messages(llm._recorded_messages[-1])
        assert json.loads(next(m.content for m in messages if m.tool_call_id == "lookup-1")) == PENDING

    release.set()
    await asyncio.wait_for(agent._get_background_event_queue().wait(), timeout=5)
    history.append(UserTextSent(content="What did you find?"))
    await collect_outputs(agent, env, history[-1].model_copy(update={"history": history.copy()}))
    assert llm._call_count == 4
    assert [e.result for e in agent.history if isinstance(e, AgentToolReturned)] == [PENDING, "done"]


async def test_empty_background_tool_finishes_without_a_completion() -> None:
    @loopback_tool(is_background=True)
    async def empty(ctx):
        for item in ():
            yield item

    agent, llm = create_agent_with_mock(
        [[StreamChunk(tool_calls=[ToolCall(id="empty-1", name="empty", is_complete=True)])]],
        tools=[empty],
    )
    user = UserTextSent(content="Run it")
    outputs = await collect_outputs(agent, TurnEnv(AgentEnv()), user.model_copy(update={"history": [user]}))
    assert not any(isinstance(o, AgentToolReturned) for o in outputs)
    assert llm._call_count == 1
    assert [e.result for e in agent.history if isinstance(e, AgentToolReturned)] == ["success"]


@pytest.mark.parametrize("preamble", [False, True])
@pytest.mark.parametrize("complete_before_next_turn", [False, True])
@pytest.mark.parametrize("turn_ended", [False, True])
async def test_background_result_stays_after_the_callers_correction(
    complete_before_next_turn: bool,
    turn_ended: bool,
    preamble: bool,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    @loopback_tool(is_background=True)
    async def lookup(ctx, day: str):
        started.set()
        await release.wait()
        return {"day": day, "available": True}

    agent, llm = create_agent_with_mock(
        [
            [
                StreamChunk(
                    text="Let me check." if preamble else None,
                    tool_calls=[
                        ToolCall(id="lookup-1", name="lookup", arguments='{"day":"Friday"}', is_complete=True)
                    ],
                )
            ],
            [StreamChunk(text="I will check Saturday.")],
            [StreamChunk(text="The Friday lookup returned.")],
        ],
        tools=[lookup],
    )
    env = TurnEnv(AgentEnv())
    friday = UserTextSent(content="Anything Friday at 2?")
    first_history = [friday]
    if turn_ended:
        first_history.append(UserTurnEnded(content=[friday]))
    first_event = first_history[-1]
    first = asyncio.create_task(
        collect_outputs(agent, env, first_event.model_copy(update={"history": first_history}))
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    if complete_before_next_turn:
        release.set()
        await asyncio.wait_for(agent._get_background_event_queue().wait(), timeout=5)

    saturday = UserTextSent(content="Actually, make that Saturday.")
    second_history = [*first_history, UserTurnStarted(), saturday]
    if turn_ended:
        second_history.append(UserTurnEnded(content=[saturday]))
    stream = agent.process(env, second_history[-1].model_copy(update={"history": second_history}))
    outputs = []
    async for output in stream:
        outputs.append(output)
        if isinstance(output, AgentSendText):
            break

    messages = _normalize_messages(llm._recorded_messages[1])
    pending = next(m for m in messages if m.tool_call_id == "lookup-1")
    assert json.loads(pending.content) == PENDING
    assert messages.index(pending) < next(i for i, m in enumerate(messages) if m.content == saturday.content)
    assert llm._call_count == 2
    release.set()
    outputs.extend([output async for output in stream])

    results = [e for e in agent.history if isinstance(e, AgentToolReturned)]
    assert [(r.tool_call_id, r.result) for r in results] == [
        ("lookup-1", PENDING),
        ("lookup-1-0", {"day": "Friday", "available": True}),
    ]
    returned = next(o for o in outputs if isinstance(o, AgentToolReturned))
    assert returned.responding_to == first_event.event_id
    messages = _normalize_messages(llm._recorded_messages[-1])
    assert messages[-1].tool_call_id == "lookup-1-0"
    assert messages[-2].tool_calls[0].arguments == '{"day": "Friday"}'
    assert next(i for i, m in enumerate(messages) if m.content == saturday.content) < len(messages) - 2


@pytest.mark.parametrize("delayed_ack", [False, True])
async def test_pending_support_preserves_foreground_speech_acknowledgements(delayed_ack: bool) -> None:
    agent, _ = create_agent_with_mock([])
    friday = UserTextSent(content="Anything Friday?")
    agent.history._set_input([friday], friday.event_id)
    agent.history._append_local(AgentSendText(text="Let me verify."))
    agent.history._append_local(AgentToolCalled(tool_call_id="lookup-1", tool_name="lookup"))
    agent.history._append_local(
        AgentToolReturned(tool_call_id="lookup-1", tool_name="lookup", result="available")
    )
    ack = AgentTextSent(content="Let me")
    inputs = [friday]
    if delayed_ack:
        saturday = UserTextSent(content="Actually Saturday.")
        inputs.extend([UserTurnStarted(), saturday, ack, UserTurnEnded(content=[saturday])])
    else:
        inputs.append(ack)
    agent.history._set_input(inputs, inputs[-1].event_id)
    messages = _normalize_messages(await agent._build_messages())
    assert messages[-1].role == "tool"
    assert messages[-1].content == "available"
    assert next(i for i, m in enumerate(messages) if m.content == "Let me") < len(messages) - 2
