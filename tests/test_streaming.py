import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import main
import streaming.stream_agent as stream_agent
import streaming.stream_llm as stream_llm
from agent.web_security import is_request_allowed
from streaming.sse_server import app as stream_app

HOSTS = ["localhost", "127.0.0.1", "::1"]
LOCAL = "http://localhost:8001"


def _script(monkeypatch, actions):
    queue = list(actions)

    async def fake_next_action(state, model=None, timeout_s=None):
        yield {"type": "action", "action": queue.pop(0), "elapsed_ms": 1.0}

    monkeypatch.setattr(stream_agent, "stream_next_action", fake_next_action)


def _run(tmp_path, **kwargs):
    async def collect():
        return [e async for e in stream_agent.run_streaming_agent(
            "task", workspace_dir=str(tmp_path / "ws"), **kwargs)]

    return asyncio.run(collect())


@pytest.mark.parametrize("host,origin,allowed", [
    ("localhost:8001", None, True),
    ("localhost:8001", LOCAL, True),
    ("127.0.0.1:9000", "http://127.0.0.1:9000", True),
    ("[::1]:8001", None, True),
    ("localhost:8001", "https://evil.example", False),
    ("localhost:8001", "null", False),
    ("evil.example:8001", "http://evil.example:8001", False),
    ("", None, False),
])
def test_host_and_origin_guard(host, origin, allowed):
    assert is_request_allowed(host, origin, HOSTS, [LOCAL]) is allowed


@pytest.mark.parametrize("app,path,body", [
    (stream_app, "/stream/run", {"task": "x"}),
    (main.app, "/chat", {"message": "x"}),
])
def test_other_websites_cannot_start_the_agent(monkeypatch, app, path, body):
    def fail(*args, **kwargs):
        raise AssertionError("agent must not run")

    monkeypatch.setattr(main, "run_agent", fail)
    monkeypatch.setattr(stream_agent, "run_streaming_agent", fail)
    client = TestClient(app, base_url="http://localhost")
    assert client.post(path, json=body, headers={"Origin": "https://evil.example"}).status_code == 403


def test_stream_writes_and_runs_inside_workspace(monkeypatch, tmp_path):
    _script(monkeypatch, [
        {"action": "write_file", "path": "a.txt", "content": "hi"},
        {"action": "run", "cmd": "cat a.txt"},
        {"action": "finish", "final": "ok"},
    ])
    events = _run(tmp_path)
    assert (tmp_path / "ws" / "a.txt").read_text() == "hi"
    assert "hi" in [e for e in events if e["type"] == "tool_done"][1]["result"]
    assert events[-1]["result"] == "ok"


def test_stream_honours_allow_shell(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_ALLOW_SHELL", "false")
    _script(monkeypatch, [{"action": "run", "cmd": "touch ran"}, {"action": "finish"}])
    events = _run(tmp_path)
    assert "disabled" in next(e for e in events if e["type"] == "tool_done")["result"]
    assert not (tmp_path / "ws" / "ran").exists()


def test_stream_refuses_changes_when_approval_required(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_REQUIRE_APPROVAL", "true")
    _script(monkeypatch, [{"action": "write_file", "path": "a", "content": "b"}, {"action": "finish"}])
    _run(tmp_path)
    assert not (tmp_path / "ws" / "a").exists()


def _mock_ollama(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(stream_llm.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def _next_action(timeout_s):
    async def collect():
        return [e async for e in stream_llm.stream_next_action(
            {"task": "t", "history": []}, timeout_s=timeout_s)]

    return asyncio.run(collect())


def test_llm_tokens_become_an_action(monkeypatch):
    parts = ['{"action": ', '"finish", "final": "done"}']
    body = "\n".join(json.dumps({"response": p, "done": p is parts[-1]}) for p in parts)
    _mock_ollama(monkeypatch, lambda request: httpx.Response(200, text=body))
    events = _next_action(5)
    assert [e["type"] for e in events] == ["token", "token", "action"]
    assert events[-1]["action"] == {"action": "finish", "final": "done"}


def test_llm_step_times_out(monkeypatch):
    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"response": "x"}\n'
            await asyncio.sleep(5)

    _mock_ollama(monkeypatch, lambda request: httpx.Response(200, stream=Slow()))
    assert _next_action(0.2)[-1]["type"] == "timeout"
