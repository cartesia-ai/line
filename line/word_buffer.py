"""Word-buffering wrapper for pronunciation dictionary support.

LLM streaming breaks words across token boundaries (e.g., "Humana" → " Hum" + "ana").
TTS pronunciation dictionaries match per-chunk, so split words never match.
This wrapper buffers streamed text and emits complete words.
"""

from __future__ import annotations

from typing import AsyncIterable, Union, overload

from line.agent import Agent, TurnEnv, call_agent
from line.events import AgentSendText, InputEvent, OutputEvent


@overload
def word_buffer(
    source: AsyncIterable[OutputEvent], *, strategy: str = "auto"
) -> AsyncIterable[OutputEvent]: ...


@overload
def word_buffer(source: Agent, *, strategy: str = "auto") -> WordBufferingWrapper: ...


def word_buffer(
    source: Union[Agent, AsyncIterable[OutputEvent]], *, strategy: str = "auto"
) -> Union[WordBufferingWrapper, AsyncIterable[OutputEvent]]:
    """Buffer text and emit complete words for pronunciation dictionary support.

    Accepts either an Agent or an AsyncIterable of OutputEvents. Text with
    different responding_to IDs is buffered separately.

    Args:
        source: An Agent to wrap, or an AsyncIterable[OutputEvent] to buffer.
        strategy: Buffering strategy.
            "auto" (default): Buffer on whitespace for space-delimited scripts,
                emit immediately for CJK/Thai/Khmer/Lao scripts.
            "space": Always buffer on whitespace boundaries only.

    Returns:
        If given an Agent: a wrapped agent satisfying the Agent protocol.
        If given an AsyncIterable: a buffered AsyncIterable[OutputEvent].
    """
    if strategy not in ("auto", "space"):
        raise ValueError(f"Unknown strategy: {strategy!r}. Must be 'auto' or 'space'.")
    if hasattr(source, "__aiter__"):
        return _buffer_events(source, strategy)  # type: ignore[arg-type]
    return WordBufferingWrapper(source, strategy=strategy)  # type: ignore[arg-type]


class WordBufferingWrapper:
    """Buffers AgentSendText and emits complete words.

    Keeps words together within a response so pronunciation overrides
    can match them. Text from different responses is emitted separately.
    """

    def __init__(self, agent: Agent, strategy: str = "auto") -> None:
        self._agent = agent
        self._strategy = strategy

    async def process(self, env: TurnEnv, event: InputEvent) -> AsyncIterable[OutputEvent]:
        async for output in _buffer_events(call_agent(self._agent, env, event), self._strategy):
            yield output

    async def cleanup(self) -> None:
        """Delegate cleanup to the inner agent if it supports it."""
        if hasattr(self._agent, "cleanup"):
            await self._agent.cleanup()


async def _buffer_events(events: AsyncIterable[OutputEvent], strategy: str) -> AsyncIterable[OutputEvent]:
    """Core buffering logic operating on an async iterable of events."""
    text_buffer = ""
    last_interruptible = True
    responding_to: str | None = None
    pending_non_interruptible: set[str | None] = set()

    def buffered_text(text: str) -> AgentSendText:
        return AgentSendText(text=text, interruptible=last_interruptible, responding_to=responding_to)

    async for output in events:
        if not isinstance(output, AgentSendText):
            yield output
            continue

        # An empty chunk can affect its own buffered word or prefix the
        # next word for its ID. It must never split another reply's word.
        if not output.text:
            if text_buffer and output.responding_to == responding_to:
                last_interruptible = last_interruptible and output.interruptible
            elif not output.interruptible:
                pending_non_interruptible.add(output.responding_to)
            continue

        # A single emission can only be attributed to one input event.
        if output.responding_to != responding_to:
            if text_buffer:
                yield buffered_text(text_buffer)
                text_buffer = ""
            last_interruptible = True
            responding_to = output.responding_to

        interruptible = output.interruptible and responding_to not in pending_non_interruptible
        pending_non_interruptible.discard(responding_to)
        text_buffer += output.text
        last_interruptible = last_interruptible and interruptible

        # Auto strategy: if new text contains CJK/spaceless script, flush immediately
        if strategy == "auto" and _contains_spaceless_script(output.text):
            if text_buffer:
                yield buffered_text(text_buffer)
                text_buffer = ""
                last_interruptible = True
            continue

        # Emit complete words (up to last whitespace)
        last_ws = _rfind_whitespace(text_buffer)
        if last_ws >= 0:
            to_emit = text_buffer[: last_ws + 1]
            text_buffer = text_buffer[last_ws + 1 :]
            if to_emit:
                yield buffered_text(to_emit)
                if not text_buffer:
                    last_interruptible = True

    # Flush remaining buffer
    if text_buffer:
        yield buffered_text(text_buffer)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_WHITESPACE = frozenset(" \t\n\r\x0b\x0c")


def _rfind_whitespace(text: str) -> int:
    """Return the index of the last whitespace character, or -1."""
    for i in range(len(text) - 1, -1, -1):
        if text[i] in _WHITESPACE:
            return i
    return -1


def _contains_spaceless_script(text: str) -> bool:
    """Check if text contains characters from scripts that don't use spaces between words."""
    for ch in text:
        if _is_spaceless_char(ch):
            return True
    return False


def _is_spaceless_char(ch: str) -> bool:
    """Check if a character belongs to a script without inter-word spaces."""
    cp = ord(ch)
    return (
        # CJK Unified Ideographs
        0x4E00 <= cp <= 0x9FFF
        # CJK Extension A
        or 0x3400 <= cp <= 0x4DBF
        # CJK Compatibility Ideographs
        or 0xF900 <= cp <= 0xFAFF
        # Hiragana
        or 0x3040 <= cp <= 0x309F
        # Katakana
        or 0x30A0 <= cp <= 0x30FF
        # Hangul Syllables
        or 0xAC00 <= cp <= 0xD7AF
        # Hangul Jamo
        or 0x1100 <= cp <= 0x11FF
        # Thai
        or 0x0E00 <= cp <= 0x0E7F
        # Lao
        or 0x0E80 <= cp <= 0x0EFF
        # Khmer
        or 0x1780 <= cp <= 0x17FF
    )
