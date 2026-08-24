"""Tests for DeepSeek V4 reproducibility gate.

Covers temperature effective semantics, reasoning_effort configuration and
the reasoning_content tool-call replay path. No network access.
"""

import json
import sys
from types import SimpleNamespace

import pytest

from corecoder.config import Config
from corecoder.llm import LLM, LiteLLM, LLMResponse
from corecoder.trace import TraceRecorder
from eval.runner import experiment_metadata


# ---------------------------------------------------------------------------
# temperature effective semantics
# ---------------------------------------------------------------------------

def test_thinking_enabled_temperature_not_effective(monkeypatch):
    monkeypatch.setenv("CORECODER_THINKING_MODE", "enabled")
    meta = experiment_metadata("deepseek-v4-flash", 300, 1)
    assert meta["temperature"] == 0.0
    assert meta["temperature_requested"] == 0.0
    assert meta["temperature_effective"] is False


def test_thinking_disabled_temperature_effective(monkeypatch):
    monkeypatch.setenv("CORECODER_THINKING_MODE", "disabled")
    meta = experiment_metadata("deepseek-v4-flash", 300, 1)
    assert meta["temperature_effective"] is True


def test_non_deepseek_temperature_effective(monkeypatch):
    # other providers must not be assumed to follow the DeepSeek rule
    monkeypatch.setenv("CORECODER_THINKING_MODE", "enabled")
    meta = experiment_metadata("gpt-5.4", 300, 1)
    assert meta["temperature_effective"] is True


# ---------------------------------------------------------------------------
# reasoning_effort configuration
# ---------------------------------------------------------------------------

def test_reasoning_effort_high_config(monkeypatch):
    monkeypatch.setenv("CORECODER_REASONING_EFFORT", "high")
    assert Config.from_env().reasoning_effort == "high"


def test_reasoning_effort_max_config(monkeypatch):
    monkeypatch.setenv("CORECODER_REASONING_EFFORT", "max")
    assert Config.from_env().reasoning_effort == "max"


def test_reasoning_effort_default(monkeypatch):
    monkeypatch.delenv("CORECODER_REASONING_EFFORT", raising=False)
    assert Config.from_env().reasoning_effort is None  # provider default


def test_reasoning_effort_invalid_falls_back(monkeypatch):
    monkeypatch.setenv("CORECODER_REASONING_EFFORT", "low")
    assert Config.from_env().reasoning_effort is None


def test_provider_default_metadata(monkeypatch):
    monkeypatch.delenv("CORECODER_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("CORECODER_THINKING_MODE", raising=False)
    meta = experiment_metadata("deepseek-v4-flash", 300, 1)
    assert meta["reasoning_effort"] == "provider_default"
    assert meta["thinking_mode"] == "provider_default"


def _request_params(thinking, effort):
    llm = LLM.__new__(LLM)
    llm.model = "deepseek-v4-flash"
    llm.extra = {}
    llm.thinking_mode = thinking
    llm.reasoning_effort = effort
    return llm._request_params([{"role": "user", "content": "hi"}], None)


def test_request_params_enabled_high():
    params = _request_params("enabled", "high")
    assert params["extra_body"]["thinking"] == {"type": "enabled"}
    assert params["extra_body"]["reasoning_effort"] == "high"


def test_request_params_enabled_max():
    params = _request_params("enabled", "max")
    assert params["extra_body"]["reasoning_effort"] == "max"


def test_request_params_disabled_no_effort():
    # never send reasoning_effort blindly with thinking disabled
    params = _request_params("disabled", "high")
    assert params["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in params["extra_body"]


# ---------------------------------------------------------------------------
# reasoning_content capture + replay
# ---------------------------------------------------------------------------

class _Usage:
    def __init__(self, p, c):
        self.prompt_tokens = p
        self.completion_tokens = c
        self.prompt_tokens_details = None


class _Delta:
    def __init__(self, content=None, tool_calls=None, reasoning_content=None):
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content


class _Choice:
    def __init__(self, delta):
        self.delta = delta


class _Chunk:
    def __init__(self, usage=None, choices=None):
        self.usage = usage
        self.choices = choices or []


class _ToolCallDelta:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = SimpleNamespace(name=name, arguments=arguments)


def _fake_llm(rec, chunks):
    llm = LLM(model="deepseek-v4-flash", api_key="x")
    llm.trace = rec
    llm.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kwargs: iter(chunks))
    ))
    return llm


def test_reasoning_content_captured_and_replayed(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = _fake_llm(rec, [
        _Chunk(choices=[_Choice(_Delta(reasoning_content="let me think "))]),
        _Chunk(choices=[_Choice(_Delta(reasoning_content="about the call"))]),
        _Chunk(choices=[_Choice(_Delta(tool_calls=[
            _ToolCallDelta(0, id="call_1", name="get_weather",
                           arguments='{"city": "Beijing"}')]))]),
        _Chunk(usage=_Usage(100, 20)),
    ])
    resp = llm.chat([{"role": "user", "content": "hi"}], trace_round=1)

    assert resp.reasoning_content == "let me think about the call"
    # assistant message must carry reasoning_content for the next round
    msg = resp.message
    assert msg["reasoning_content"] == "let me think about the call"
    assert msg["tool_calls"][0]["function"]["name"] == "get_weather"

    # next-round payload replays it verbatim
    next_messages = [{"role": "user", "content": "hi"}, msg]
    assert next_messages[-1]["reasoning_content"] == "let me think about the call"

    # trace: length only, never the reasoning text
    lines = [json.loads(l) for l in open(tmp_path / "t.jsonl", encoding="utf-8")]
    ends = [ev for ev in lines if ev["event"] == "llm_end"]
    assert ends[0]["metadata"]["reasoning_content_len"] == len("let me think about the call")
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "let me think about the call" not in text


def test_plain_response_has_no_reasoning_content(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = _fake_llm(rec, [
        _Chunk(choices=[_Choice(_Delta(content="hello"))]),
        _Chunk(usage=_Usage(10, 5)),
    ])
    resp = llm.chat([{"role": "user", "content": "hi"}])
    assert resp.reasoning_content == ""
    assert "reasoning_content" not in resp.message


def test_openai_legacy_response_untouched(tmp_path):
    # delta without a reasoning_content attribute at all (OpenAI models)
    class PlainDelta:
        content = "ok"

    class PlainChoice:
        delta = PlainDelta()

    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = _fake_llm(rec, [
        _Chunk(choices=[PlainChoice()]),
        _Chunk(usage=_Usage(5, 2)),
    ])
    resp = llm.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "ok"
    assert resp.reasoning_content == ""
    assert resp.message == {"role": "assistant", "content": "ok"}


def test_litellm_path_captures_reasoning_content(tmp_path, monkeypatch):
    import types
    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = lambda **kwargs: iter([
        _Chunk(choices=[_Choice(_Delta(reasoning_content="chain"))]),
        _Chunk(choices=[_Choice(_Delta(content="answer"))]),
        _Chunk(usage=_Usage(10, 5)),
    ])
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    rec = TraceRecorder(tmp_path / "t.jsonl")
    llm = LiteLLM(model="deepseek-v4-flash")
    llm.trace = rec
    resp = llm.chat([{"role": "user", "content": "hi"}])
    assert resp.reasoning_content == "chain"
    assert resp.message["reasoning_content"] == "chain"
    assert resp.content == "answer"


def test_experiment_metadata_records_reasoning_fields(monkeypatch):
    monkeypatch.setenv("CORECODER_THINKING_MODE", "enabled")
    monkeypatch.setenv("CORECODER_REASONING_EFFORT", "high")
    monkeypatch.setenv("CORECODER_TEMPERATURE", "0.3")
    meta = experiment_metadata("deepseek-v4-flash", 300, 1)
    assert meta["thinking_mode"] == "enabled"
    assert meta["reasoning_effort"] == "high"
    assert meta["temperature_requested"] == 0.3
    assert meta["temperature_effective"] is False
    assert meta["max_rounds"] == 50
    assert meta["commit_sha"].startswith(("git:", "sha256:"))
