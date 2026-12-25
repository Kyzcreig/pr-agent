"""Fork-only streaming path (config.stream_timing_dir / config.stream_idle_timeout), on the wire.

Each test drives LiteLLMAIHandler.chat_completion through litellm against a local OpenAI-compatible
server, so the request body, the number of provider calls and the timing files are the real ones.
"""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import litellm
import pytest

from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.config_loader import get_settings

_USAGE = {
    "prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
    "prompt_tokens_details": {"cached_tokens": 60},
    "completion_tokens_details": {"reasoning_tokens": 30},
}
_KEYS = ("config.stream_timing_dir", "config.stream_idle_timeout", "config.num_retries", "config.ai_timeout",
         "config.retry_same_model_on_timeout", "config.same_model_attempts", "openai.key")


def _delta(**delta):
    return {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


@pytest.fixture
def provider():
    """``provider.silent``: how many of the first requests send one event and then nothing."""
    class Provider:
        bodies: list = []
        silent = 0
        pause = 0.0
        url = ""

    state = Provider()
    state.bodies = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.bodies.append(body)
            call = len(state.bodies)
            self.send_response(200)
            if not body.get("stream"):
                payload = json.dumps({
                    "id": "c", "object": "chat.completion", "created": 0, "model": "m", "usage": _USAGE,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                                 "finish_reason": "stop"}]}).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self._send(_delta(role="assistant", reasoning_content="think"))
            if call <= state.silent:
                release.wait(20)
                return
            time.sleep(state.pause)
            self._send(_delta(content="hel"))
            self._send(_delta(content="lo"))
            last = _delta()
            last["choices"][0]["finish_reason"] = "stop"
            self._send(last)
            self._send({**_delta(), "choices": [], "usage": _USAGE})
            self.wfile.write(b"data: [DONE]\n\n")

        def _send(self, chunk):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    previous = {key: get_settings().get(key, None) for key in _KEYS}
    for key, value in zip(_KEYS, (None, None, 0, 20, False, 1, "test-key"), strict=True):
        get_settings().set(key, value)
    yield state
    release.set()
    server.shutdown()
    server.server_close()
    for key, value in previous.items():
        get_settings().set(key, value)


def _complete(url):
    handler = LiteLLMAIHandler()
    handler.api_base = url
    result = asyncio.run(handler.chat_completion(model="openai/fake", system="s", user="u"))
    return result, handler.last_usage


def _rows(directory):
    return sorted((json.loads(p.read_text()) for p in directory.glob("*.json")), key=lambda r: r["startedAt"])


def test_unset_sends_the_request_unstreamed(provider):
    assert _complete(provider.url)[0] == ("hello", "stop")
    assert "stream" not in provider.bodies[0] and "stream_options" not in provider.bodies[0]


def test_streamed_result_and_usage_match_the_unstreamed_ones(provider, tmp_path):
    plain, plain_usage = _complete(provider.url)
    get_settings().set("config.stream_timing_dir", str(tmp_path))
    provider.pause = 0.4
    streamed, streamed_usage = _complete(provider.url)
    assert streamed == plain
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert streamed_usage[key] == plain_usage[key]
    assert {k: v for k, v in provider.bodies[1].items() if k not in ("stream", "stream_options")} == provider.bodies[0]
    (row,) = _rows(tmp_path)
    assert row["status"] == "completed" and row["resend"] == 0
    assert (row["inputTokens"], row["cachedTokens"], row["reasoningTokens"], row["outputTokens"]) == (100, 60, 30, 40)
    assert row["firstEventS"] < row["longestGapS"] and 0.3 < row["longestGapS"] <= row["lastEventS"] <= row["endS"]
    assert (row["reasoningChars"], row["outputChars"]) == (5, 5)


def test_a_silent_stream_is_sent_again_once(provider, tmp_path):
    provider.silent = 1
    get_settings().set("config.stream_timing_dir", str(tmp_path))
    get_settings().set("config.stream_idle_timeout", 0.5)
    assert _complete(provider.url)[0] == ("hello", "stop")
    assert len(provider.bodies) == 2 and provider.bodies[0] == provider.bodies[1]
    assert [(r["status"], r["resend"]) for r in _rows(tmp_path)] == [("idle-timeout", 0), ("completed", 1)]


def test_two_silences_fail_as_a_timeout_after_exactly_one_resend(provider):
    provider.silent = 9
    get_settings().set("config.stream_idle_timeout", 0.5)
    with pytest.raises(litellm.Timeout, match="no stream event for 0.5s, twice"):
        _complete(provider.url)
    assert len(provider.bodies) == 2


def test_ai_timeout_stays_the_total_budget(provider, tmp_path):
    provider.silent = 9
    get_settings().set("config.ai_timeout", 1)
    get_settings().set("config.stream_timing_dir", str(tmp_path))
    started = time.monotonic()
    with pytest.raises(litellm.Timeout, match="timeout value=1"):
        _complete(provider.url)
    assert time.monotonic() - started < 10
    assert len(provider.bodies) == 1
    (row,) = _rows(tmp_path)
    assert row["status"] == "timeout" and row["longestGapS"] > 0.5


def test_the_file_exists_while_the_call_runs(provider, tmp_path):
    """The caller may kill this process at its own wall: what is on disk then is the record."""
    provider.silent = 9
    get_settings().set("config.stream_timing_dir", str(tmp_path))
    seen = []

    async def cut():
        handler = LiteLLMAIHandler()
        handler.api_base = provider.url
        task = asyncio.create_task(handler.chat_completion(model="openai/fake", system="s", user="u"))
        await asyncio.sleep(1.5)
        seen.extend(_rows(tmp_path))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(cut())
    assert [r["status"] for r in seen] == ["running"]
