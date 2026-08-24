"""Tests for cache-aware cost accounting and reproducibility metadata.

Covers DeepSeek V4 pricing, cache split semantics, trace/eval aggregation,
markdown cost precision and thinking-mode configuration. No network access.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from corecoder.config import Config
from corecoder.llm import LLM, _usage_cache_split
from corecoder.trace import TraceRecorder, summarize_trace
from eval import runner
from eval.runner import (
    experiment_metadata,
    report_markdown,
    run_one,
    save_json_report,
    summarize,
)


def _cost(llm_model, prompt, completion, hit=None, miss=None):
    llm = LLM.__new__(LLM)
    llm.model = llm_model
    return llm._estimate_cost(prompt, completion, hit, miss)


# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------

def test_deepseek_v4_flash_pricing_exact():
    cost, mode = _cost("deepseek-v4-flash", 1000, 500, hit=800, miss=200)
    # (800*0.0028 + 200*0.14 + 500*0.28) / 1e6 = 0.00017024 -> rounded to 6 dp
    assert mode == "exact"
    assert cost == pytest.approx(0.00017, abs=1e-12)


def test_deepseek_v4_pro_pricing_exact():
    cost, mode = _cost("deepseek-v4-pro", 1000, 500, hit=800, miss=200)
    # (800*0.003625 + 200*0.435 + 500*0.87) / 1e6 = 0.0005249 -> 0.000525
    expected = round((800 * 0.003625 + 200 * 0.435 + 500 * 0.87) / 1e6, 6)
    assert mode == "exact"
    assert cost == pytest.approx(expected, abs=1e-12)


def test_all_miss_cost_is_exact_when_split_reported():
    cost, mode = _cost("deepseek-v4-flash", 1000, 0, hit=0, miss=1000)
    assert mode == "exact"
    assert cost == pytest.approx(1000 * 0.14 / 1e6, abs=1e-9)


def test_mixed_cache_cost():
    cost, mode = _cost("deepseek-v4-flash", 10000, 2000, hit=7000, miss=3000)
    expected = round(
        7000 * 0.0028 / 1e6
        + 3000 * 0.14 / 1e6
        + 2000 * 0.28 / 1e6,
        6,
    )
    assert mode == "exact"
    assert cost == pytest.approx(expected, abs=1e-12)


def test_missing_cache_split_is_upper_bound():
    cost, mode = _cost("deepseek-v4-flash", 1000, 500, hit=None, miss=None)
    assert mode == "upper_bound"
    # all input charged at the miss rate -> upper bound
    assert cost == pytest.approx((1000 * 0.14 + 500 * 0.28) / 1e6, abs=1e-9)


def test_unknown_model_remains_unavailable():
    cost, mode = _cost("some-custom-model", 100, 50)
    assert cost is None
    assert mode == "unavailable"


def test_legacy_pricing_unchanged():
    # value identical to the old (input, output) formula
    cost, mode = _cost("gpt-4o", 1000, 500)
    assert cost == pytest.approx(1000 * 2.5 / 1e6 + 500 * 10 / 1e6, abs=1e-9)
    assert mode == "upper_bound"  # legacy has no cache split


def test_usage_cache_split_helper():
    class Details:
        cached_tokens = 40

    class Usage:
        prompt_tokens = 100
        prompt_tokens_details = Details()

    assert _usage_cache_split(Usage()) == (40, 60)
    assert _usage_cache_split(None) == (None, None)

    class NoDetails:
        prompt_tokens = 100

    assert _usage_cache_split(NoDetails()) == (None, None)


# ---------------------------------------------------------------------------
# trace aggregation
# ---------------------------------------------------------------------------

def _trace_with_llm_ends(path: Path, ends):
    rec = TraceRecorder(path)
    rec.record("agent_start", agent_id="main", metadata={"input_len": 1})
    for i, end in enumerate(ends):
        rec.record("llm_end", round=i + 1, model="deepseek-v4-flash",
                   prompt_tokens=end[0], completion_tokens=end[1],
                   prompt_cache_hit_tokens=end[2], prompt_cache_miss_tokens=end[3],
                   cost_usd=end[4], cost_estimation_mode=end[5])
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()


def test_cache_token_trace_aggregation(tmp_path):
    path = tmp_path / "t.jsonl"
    _trace_with_llm_ends(path, [
        (100, 20, 60, 40, 0.0001, "exact"),
        (200, 40, 0, 200, 0.0002, "exact"),
    ])
    s = summarize_trace(path)
    assert s["prompt_cache_hit_tokens"] == 60
    assert s["prompt_cache_miss_tokens"] == 240
    assert s["cache_hit_rate"] == pytest.approx(60 / 300, abs=1e-6)
    assert s["cost_estimation_mode"] == "exact"


def test_cache_hit_rate_none_when_no_split(tmp_path):
    path = tmp_path / "t.jsonl"
    _trace_with_llm_ends(path, [
        (100, 20, None, None, 0.0003, "upper_bound"),
    ])
    s = summarize_trace(path)
    assert s["prompt_cache_hit_tokens"] == 0
    assert s["prompt_cache_miss_tokens"] == 0
    assert s["cache_hit_rate"] is None
    assert s["cost_estimation_mode"] == "upper_bound"


def test_cost_estimation_mode_merge_mixed(tmp_path):
    path = tmp_path / "t.jsonl"
    _trace_with_llm_ends(path, [
        (100, 20, 50, 50, 0.0001, "exact"),
        (100, 20, None, None, 0.0003, "upper_bound"),
    ])
    s = summarize_trace(path)
    assert s["cost_estimation_mode"] == "upper_bound"


def test_cost_estimation_mode_unavailable_when_unknown_model(tmp_path):
    rec = TraceRecorder(tmp_path / "t.jsonl")
    rec.record("agent_start", agent_id="main", metadata={"input_len": 1})
    rec.record("llm_end", round=1, model="custom-x", prompt_tokens=10,
               completion_tokens=5, cost_usd=None, cost_estimation_mode="unavailable")
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()
    s = summarize_trace(tmp_path / "t.jsonl")
    assert s["cost_estimation_mode"] == "unavailable"
    assert s["estimated_cost"] is None


# ---------------------------------------------------------------------------
# eval-level aggregation and reporting
# ---------------------------------------------------------------------------

def _eval_result(**overrides):
    base = {
        "task": "001_fake", "attempt": 1, "model": "deepseek-v4-flash",
        "passed": True, "total_score": 100.0, "elapsed": 1.0,
        "metrics_available": True, "trace_complete": True,
        "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
        "prompt_cache_hit_tokens": 60, "prompt_cache_miss_tokens": 40,
        "cache_hit_rate": 0.6, "estimated_cost": 0.0001,
        "cost_estimation_mode": "exact", "llm_calls": 1, "tool_calls": 1,
        "reasoning_llm_calls": 1, "summary_llm_calls": 0,
        "retry_count": 0, "compression_count": 0, "approval_count": 0,
        "parallel_batches": 0, "serial_batches": 1,
        "output_tail": "",
    }
    base.update(overrides)
    return base


def test_eval_cost_coverage():
    results = [
        _eval_result(attempt=1),                                            # cost known
        _eval_result(attempt=2, estimated_cost=None,
                     cost_estimation_mode="unavailable"),                    # no cost
        _eval_result(attempt=3, metrics_available=False, estimated_cost=None),  # no trace
    ]
    s = summarize(results)["overall"]
    assert s["cost_coverage"] == pytest.approx(0.5)  # 1 of 2 available attempts
    assert s["cache_hit_rate"] == pytest.approx(0.6, abs=1e-6)


def test_eval_cache_hit_rate_token_weighted():
    results = [
        _eval_result(attempt=1, prompt_cache_hit_tokens=60, prompt_cache_miss_tokens=40),
        _eval_result(attempt=2, prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=200),
    ]
    s = summarize(results)["overall"]
    # token-weighted: (60 + 0) / (100 + 200) = 0.2, not the average of rates
    assert s["cache_hit_rate"] == pytest.approx(60 / 300, abs=1e-6)


def test_markdown_small_cost_precision():
    results = [_eval_result(estimated_cost=0.00011)]
    md = report_markdown(results, model="deepseek-v4-flash")
    # costs must keep 6 decimals, never rounded to $0.00
    assert "0.000110" in md


def test_json_serializes_new_fields(tmp_path):
    results = [_eval_result()]
    path = tmp_path / "r.json"
    metadata = {"model": "deepseek-v4-flash", "source_version": "git:x",
                "thinking_mode": "enabled", "repeats": 1, "timeout_seconds": 30}
    save_json_report(path, metadata, results)
    payload = json.loads(path.read_text(encoding="utf-8"))
    r = payload["results"][0]
    assert r["prompt_cache_hit_tokens"] == 60
    assert r["prompt_cache_miss_tokens"] == 40
    assert r["cache_hit_rate"] == 0.6
    assert r["cost_estimation_mode"] == "exact"


# ---------------------------------------------------------------------------
# thinking mode / reproducibility metadata
# ---------------------------------------------------------------------------

def test_thinking_mode_default_configuration(monkeypatch):
    monkeypatch.delenv("CORECODER_THINKING_MODE", raising=False)
    cfg = Config.from_env()
    assert cfg.thinking_mode is None  # provider default


def test_thinking_mode_env_parsing(monkeypatch):
    monkeypatch.setenv("CORECODER_THINKING_MODE", "enabled")
    assert Config.from_env().thinking_mode == "enabled"
    monkeypatch.setenv("CORECODER_THINKING_MODE", "disabled")
    assert Config.from_env().thinking_mode == "disabled"
    monkeypatch.setenv("CORECODER_THINKING_MODE", "garbage")
    assert Config.from_env().thinking_mode is None  # invalid -> provider default


def test_experiment_metadata_records_thinking_mode(monkeypatch):
    monkeypatch.setenv("CORECODER_THINKING_MODE", "enabled")
    meta = experiment_metadata("deepseek-v4-flash", 300, 1)
    assert meta["thinking_mode"] == "enabled"
    assert meta["model"] == "deepseek-v4-flash"
    assert meta["commit_sha"].startswith(("git:", "sha256:"))
    assert meta["max_rounds"] == 50
    monkeypatch.delenv("CORECODER_THINKING_MODE", raising=False)
    assert experiment_metadata("m", 300, 1)["thinking_mode"] == "provider_default"


def test_llm_request_params_thinking_mode():
    llm = LLM.__new__(LLM)
    llm.model = "deepseek-v4-flash"
    llm.extra = {}
    llm.thinking_mode = "enabled"
    params = llm._request_params([{"role": "user", "content": "hi"}], None)
    assert params["extra_body"] == {"thinking": {"type": "enabled"}}
    llm.thinking_mode = None
    params = llm._request_params([{"role": "user", "content": "hi"}], None)
    assert "extra_body" not in params  # provider default: not sent


# ---------------------------------------------------------------------------
# eval result propagation through run_one
# ---------------------------------------------------------------------------

def _make_task(tmp_path):
    d = tmp_path / "001_fake"
    (d / "setup").mkdir(parents=True)
    (d / "setup" / "main.py").write_text("print('ok')\n")
    (d / "instruction.txt").write_text("fix it")
    (d / "metadata.json").write_text(json.dumps({
        "difficulty": "basic", "capabilities": ["targeted_fix"],
        "timeout_seconds": 30,
    }))
    (d / "judge.py").write_text("def judge(workdir):\n    return (True, 'ok')\n")
    return d


def test_run_one_propagates_cache_fields(tmp_path, monkeypatch):
    from corecoder.trace import TraceRecorder as TR

    def fake_run(cmd, **kwargs):
        tp = Path(kwargs["env"]["CORECODER_TRACE_FILE"])
        rec = TR(tp)
        rec.record("agent_start", agent_id="main", metadata={"input_len": 1})
        rec.record("llm_end", round=1, model="deepseek-v4-flash",
                   prompt_tokens=100, completion_tokens=20,
                   prompt_cache_hit_tokens=60, prompt_cache_miss_tokens=40,
                   cost_usd=0.0001, cost_estimation_mode="exact")
        rec.record("agent_end", agent_id="main", status="ok")
        rec.close()
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = run_one(_make_task(tmp_path), model="deepseek-v4-flash")
    assert result["metrics_available"] is True
    assert result["prompt_cache_hit_tokens"] == 60
    assert result["prompt_cache_miss_tokens"] == 40
    assert result["cache_hit_rate"] == pytest.approx(0.6, abs=1e-6)
    assert result["estimated_cost"] == pytest.approx(0.0001, abs=1e-9)
    assert result["cost_estimation_mode"] == "exact"
