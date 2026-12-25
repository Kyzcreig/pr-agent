"""Streamed completion with per-call timing and an idle timeout (fork-only, t_285763b1).

Both settings are unset by default, and then ``LiteLLMAIHandler`` sends its request as before:

* ``config.stream_timing_dir``: write one JSON file per provider call into this directory. The file is
  rewritten while the stream runs, so a caller that kills this process still has the numbers up to then.
* ``config.stream_idle_timeout``: seconds without any stream event (the wait for the first one included)
  before the request is dropped and sent again, ONCE. A second silence raises ``litellm.Timeout``.

``config.ai_timeout`` stays the total budget of the call, resend included, as it is without streaming.
"""
import asyncio
import json
import os
import time
import uuid

import litellm

from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

_WRITE_EVERY_SECONDS = 1.0


def stream_settings() -> tuple[str | None, float | None]:
    """(timing dir, idle timeout in seconds); None for each one that is unset or invalid."""
    config = get_settings().config
    raw = config.get("stream_idle_timeout", None)
    try:
        idle = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        get_logger().warning(f"Ignoring invalid config.stream_idle_timeout: {raw!r}")
        idle = None
    return (config.get("stream_timing_dir", None) or None), (idle if idle and idle > 0 else None)


class _CallTiming:
    """One provider call. Seconds are measured from the moment the request is sent."""

    def __init__(self, directory: str | None, model: str, resend: int):
        self._path = os.path.join(directory, f"{uuid.uuid4().hex}.json") if directory else None
        self._start = self._last = time.monotonic()
        self._written = 0.0
        self.row = {
            "startedAt": round(time.time(), 3), "model": model, "resend": resend, "turns": 1,
            "firstEventS": None, "lastEventS": None, "longestGapS": 0.0, "events": 0,
            "reasoningChars": 0, "outputChars": 0, "status": "running",
        }
        self._write()

    def event(self, reasoning: str | None = None, content: str | None = None) -> None:
        now = time.monotonic()
        row = self.row
        if row["firstEventS"] is None:
            row["firstEventS"] = round(now - self._start, 3)
        else:
            row["longestGapS"] = max(row["longestGapS"], round(now - self._last, 3))
        self._last = now
        row["lastEventS"] = round(now - self._start, 3)
        row["events"] += 1
        row["reasoningChars"] += len(reasoning or "")
        row["outputChars"] += len(content or "")
        if now - self._written >= _WRITE_EVERY_SECONDS:
            self._write()

    def finish(self, status: str, usage: dict | None = None) -> None:
        row = self.row
        now = time.monotonic()
        row["status"] = status
        row["endS"] = round(now - self._start, 3)
        if row["firstEventS"] is not None:
            row["longestGapS"] = max(row["longestGapS"], round(now - self._last, 3))
        if usage:
            row["inputTokens"] = usage.get("prompt_tokens")
            row["outputTokens"] = usage.get("completion_tokens")
            row["cachedTokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            row["reasoningTokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        self._write()

    def _write(self) -> None:
        if self._path is None:
            return
        self._written = time.monotonic()
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(self._path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(self.row, fh)
            os.replace(self._path + ".tmp", self._path)
        except OSError as e:  # a measurement never fails the review
            get_logger().warning(f"stream timing not written: {e}")
            self._path = None


class _Silent(Exception):
    """No stream event within the idle timeout."""


async def stream_completion(acompletion, kwargs: dict, timing_dir: str | None, idle: float | None):
    """Run one completion as a stream. Returns ``(content, finish_reason, usage dict)``."""
    kwargs = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
    budget = float(kwargs["timeout"])
    deadline = time.monotonic() + budget
    for resend in (0, 1):
        try:
            return await _one_call(acompletion, kwargs, _CallTiming(timing_dir, kwargs["model"], resend),
                                   idle, deadline, budget)
        except _Silent:
            action = "sending the request again" if resend == 0 else "giving up"
            get_logger().warning(f"No stream event for {idle:g}s from {kwargs['model']}; {action}")
    raise _timeout(kwargs["model"], f"no stream event for {idle:g}s, twice (stream idle timeout)")


async def _one_call(acompletion, kwargs, timing, idle, deadline, budget):
    response = None
    content, finish_reason, usage = "", None, {}

    async def bounded(awaitable):
        remaining = max(0.0, deadline - time.monotonic())
        limit = remaining if idle is None else min(idle, remaining)
        try:
            return await asyncio.wait_for(awaitable, limit)
        except asyncio.TimeoutError:
            if limit < remaining:
                raise _Silent() from None
            raise _timeout(kwargs["model"], f"Request timed out. - timeout value={budget}") from None

    status = "error"
    try:
        response = await bounded(acompletion(**kwargs))
        chunks = response.__aiter__()
        while True:
            try:
                chunk = await bounded(chunks.__anext__())
            except StopAsyncIteration:
                break
            reasoning = text = None
            if chunk.choices:
                choice = chunk.choices[0]
                reasoning = getattr(choice.delta, "reasoning_content", None)
                text = getattr(choice.delta, "content", None)
                content += text or ""
                finish_reason = choice.finish_reason or finish_reason
            if getattr(chunk, "usage", None):
                usage = chunk.usage.model_dump()
            timing.event(reasoning, text)
        status = "completed"
        return content, finish_reason, usage
    except _Silent:
        status = "idle-timeout"
        raise
    except litellm.Timeout:
        status = "timeout"
        raise
    finally:
        timing.finish(status, usage)
        if status != "completed" and hasattr(response, "aclose"):
            try:
                await asyncio.wait_for(response.aclose(), 5)
            except Exception as e:
                get_logger().debug(f"closing the abandoned stream failed: {e}")


def _timeout(model: str, message: str) -> litellm.Timeout:
    return litellm.Timeout(message=message, model=model, llm_provider="")
