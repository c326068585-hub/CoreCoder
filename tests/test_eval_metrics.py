"""Tests for the Eval Harness metrics pipeline (Phase 1A).

Covers run_one/run_all with mocked subprocess, real trace files parsed by the
real summarize_trace(), aggregation (trace_coverage / complete_trace_rate /
None semantics), per-task repeats, JSON/Markdown reports and baseline
comparison. No real LLM or network access.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from corecoder.trace import TraceRecorder
from eval import runner
from eval.runner import (
    compare_baseline,
    report_markdown,
    run_one,
    run_all,
    save_json_report,
    summarize,
    summarize_by_task,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def write_trace(path: Path, kind: str = "complete") -> None:
    """Write a real JSONL trace via TraceRecorder / raw lines.

    kind: complete | incomplete | empty | malformed
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "missing":
        return  # trace never created
    if kind == "empty":
        path.write_text("", encoding="utf-8")
        return
    if kind == "malformed":
        path.write_text("not json\nstill not json\n", encoding="utf-8")
        return
    if kind in ("complete", "incomplete"):
        rec = TraceRecorder(path)
        rec.record("agent_start", agent_id="main", metadata={"input_len": 4})
        rec.record("llm_end", round=1, purpose="agent_reasoning", model="m",
                   prompt_tokens=100, completion_tokens=50, cost_usd=0.001,
                   latency_ms=10.0, metadata={"tool_call_count": 1})
        rec.record("tool_start", round=1, tool_call_id="c1", tool_name="edit_file",
                   tool_args_hash="sha256:x")
        rec.record("tool_end", round=1, tool_call_id="c1", tool_name="edit_file",
                   latency_ms=5.0, status="ok", output_len=10, output_hash="sha256:y")
        if kind == "complete":
            rec.record("agent_end", agent_id="main", status="ok")
        rec.close()
        return
    raise ValueError(f"unknown trace kind: {kind}")


def make_fake_subprocess(trace_kind: str = "complete", returncode: int = 0):
    """Fake ``subprocess.run`` that asserts env wiring and writes the trace."""

    def fake_run(cmd, **kwargs):
        env = kwargs["env"]
        assert "CORECODER_TRACE_FILE" in env
        assert "CORECODER_TRACE_CONTENT" not in env  # privacy-first default
        write_trace(Path(env["CORECODER_TRACE_FILE"]), trace_kind)
        return SimpleNamespace(returncode=returncode, stdout=b"agent output", stderr=b"")

    return fake_run


def make_task_dir(root: Path, name: str, judge_body: str = "return (True, 'ok')",
                  difficulty: str = "basic", caps: list[str] | None = None,
                  timeout: int = 30) -> Path:
    d = root / name
    (d / "setup").mkdir(parents=True)
    (d / "setup" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (d / "instruction.txt").write_text("fix the thing", encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps({
        "difficulty": difficulty,
        "capabilities": caps or [],
        "timeout_seconds": timeout,
    }), encoding="utf-8")
    (d / "judge.py").write_text(f"def judge(workdir):\n    {judge_body}\n", encoding="utf-8")
    return d


def _result(**overrides) -> dict:
    base = {
        "run_id": "r", "task": "001_fake", "attempt": 1, "model": "m",
        "difficulty": "basic", "capabilities": ["fix"],
        "passed": True, "reason": "ok", "failure_type": None,
        "total_score": 100.0, "evaluation_coverage": 50.0, "dimensions": {},
        "elapsed": 1.0,
        "metrics_available": True, "trace_complete": True,
        "trace_id": "t", "trace_schema_version": "1.0",
        "llm_calls": 2, "reasoning_llm_calls": 2, "summary_llm_calls": 0,
        "tool_calls": 3, "tool_calls_by_name": {"edit_file": 3},
        "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
        "estimated_cost": 0.01, "llm_latency_ms": 10.0, "tool_latency_ms": 5.0,
        "retry_count": 1, "compression_count": 0, "compression_by_layer": {},
        "approval_count": 0, "parallel_batches": 0, "serial_batches": 1,
        "errors": {"count": 0, "by_category": {}, "first": []},
        "per_agent": {"main": {"llm_calls": 2, "tool_calls": 3}},
        "malformed_lines": 0, "output_tail": "",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# run_one: trace metrics integration
# ---------------------------------------------------------------------------

def test_run_one_normal_trace_metrics(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("complete"))

    result = run_one(task)

    assert result["passed"] is True
    assert result["metrics_available"] is True
    assert result["trace_complete"] is True
    assert result["trace_id"].startswith("trace_")
    assert result["trace_schema_version"] == "1.0"
    assert result["llm_calls"] == 1
    assert result["reasoning_llm_calls"] == 1
    assert result["summary_llm_calls"] == 0
    assert result["tool_calls"] == 1
    assert result["tool_calls_by_name"] == {"edit_file": 1}
    assert result["prompt_tokens"] == 100
    assert result["completion_tokens"] == 50
    assert result["total_tokens"] == 150
    assert result["estimated_cost"] == 0.001
    assert result["llm_latency_ms"] == 10.0
    assert result["tool_latency_ms"] == 5.0
    assert result["elapsed"] >= 0


def test_run_one_missing_trace_is_unknown_not_zero(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("missing"))

    result = run_one(task)

    assert result["passed"] is True  # task outcome independent of telemetry
    assert result["metrics_available"] is False
    assert result["trace_complete"] is False
    assert result["llm_calls"] is None
    assert result["tool_calls"] is None
    assert result["total_tokens"] is None
    assert result["estimated_cost"] is None
    assert result["prompt_tokens"] is None
    assert result["per_agent"] is None


def test_run_one_empty_trace_is_unknown_not_zero(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("empty"))

    result = run_one(task)

    assert result["metrics_available"] is False
    assert result["llm_calls"] is None
    assert result["total_tokens"] is None


def test_run_one_incomplete_trace_reports_partial_data(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("incomplete"))

    result = run_one(task)

    assert result["metrics_available"] is True
    assert result["trace_complete"] is False
    assert result["llm_calls"] == 1  # real partial data, not None, not fake
    assert result["tool_calls"] == 1
    assert result["total_tokens"] == 150


def test_run_one_malformed_trace_does_not_crash(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("malformed"))

    result = run_one(task)

    assert result["passed"] is True
    assert result["metrics_available"] is False  # no valid events -> no data
    assert result["llm_calls"] is None
    assert result["malformed_lines"] == 2  # diagnostics still reported


def test_task_pass_with_incomplete_trace_is_allowed(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake", judge_body="return (True, 'ok')")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("incomplete"))

    result = run_one(task)

    assert result["passed"] is True
    assert result["trace_complete"] is False  # independent dimensions


def test_task_fail_with_complete_trace_is_allowed(tmp_path, monkeypatch):
    task = make_task_dir(tmp_path, "001_fake", judge_body="return (False, 'nope')")
    monkeypatch.setattr(runner.subprocess, "run", make_fake_subprocess("complete"))

    result = run_one(task)

    assert result["passed"] is False
    assert result["trace_complete"] is True


def test_run_one_env_contains_trace_file_not_content(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["env"] = kwargs["env"]
        write_trace(Path(kwargs["env"]["CORECODER_TRACE_FILE"]), "complete")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    task = make_task_dir(tmp_path, "001_fake")
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    run_one(task)

    assert "CORECODER_TRACE_FILE" in seen["env"]
    assert "CORECODER_TRACE_CONTENT" not in seen["env"]


def test_trace_never_enters_judge_workdir(tmp_path, monkeypatch):
    """The trace lives outside the workdir: a judge scanning the workspace
    sees exactly the setup files and nothing telemetry-related."""
    seen = {}

    def fake_run(cmd, **kwargs):
        write_trace(Path(kwargs["env"]["CORECODER_TRACE_FILE"]), "complete")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    def judge(workdir):
        import os
        seen["files"] = sorted(os.listdir(workdir))
        return (True, "ok")

    task = make_task_dir(tmp_path, "001_fake",
                         judge_body="import os; assert '.corecoder-eval' not in os.listdir(workdir); assert not any('trace' in f for f in os.listdir(workdir)); return (True, 'ok')")
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = run_one(task)

    assert result["passed"] is True
    assert result["metrics_available"] is True


# ---------------------------------------------------------------------------
# aggregation: None semantics, coverage, repeats
# ---------------------------------------------------------------------------

def test_none_metrics_do_not_participate_in_average():
    results = [
        _result(attempt=1, total_tokens=150, estimated_cost=0.01),
        _result(attempt=2, metrics_available=False, total_tokens=None,
                estimated_cost=None),
        _result(attempt=3, total_tokens=50, estimated_cost=0.005),
    ]
    s = summarize(results)["overall"]
    assert s["avg_total_tokens"] == 100.0  # only attempts 1 and 3
    # (0.01 + 0.005) / 2 = 0.0075; attempt 2's missing cost never counts as 0
    assert s["avg_estimated_cost"] == pytest.approx(0.0075)
    assert s["total_estimated_cost"] == pytest.approx(0.015)


def test_trace_coverage_and_complete_trace_rate():
    results = [
        _result(attempt=1),                                  # available + complete
        _result(attempt=2, metrics_available=True, trace_complete=False),
        _result(attempt=3, metrics_available=False, trace_complete=False),  # missing
    ]
    s = summarize(results)["overall"]
    assert s["trace_coverage"] == pytest.approx(66.67)  # 2/3 available
    assert s["complete_trace_rate"] == pytest.approx(33.33)  # 1/3 complete


def test_repeats_per_task_success_rate():
    results = [
        _result(attempt=1, passed=True),
        _result(attempt=2, passed=False, total_score=0.0),
        _result(attempt=3, passed=True),
    ]
    by_task = summarize_by_task(results)
    assert by_task["001_fake"]["attempts"] == 3
    assert by_task["001_fake"]["success_rate"] == pytest.approx(0.6667)


def test_repeats_metrics_average():
    results = [
        _result(attempt=1, total_tokens=100, estimated_cost=0.01, llm_calls=2),
        _result(attempt=2, total_tokens=300, estimated_cost=0.03, llm_calls=6),
    ]
    by_task = summarize_by_task(results)
    t = by_task["001_fake"]
    assert t["average_tokens"] == 200.0
    assert t["average_cost"] == pytest.approx(0.02)
    assert t["average_llm_calls"] == 4.0
    assert t["average_elapsed"] == 1.0


def test_single_repeat_summary():
    results = [_result()]
    by_task = summarize_by_task(results)
    assert by_task["001_fake"]["attempts"] == 1
    assert by_task["001_fake"]["success_rate"] == 1.0


def test_difficulty_and_capability_aggregates():
    results = [
        _result(task="a", difficulty="basic", capabilities=["fix"]),
        _result(task="b", difficulty="advanced", capabilities=["fix", "design"],
                passed=False, total_score=0.0),
    ]
    s = summarize(results)
    assert s["difficulty"]["basic"]["attempts"] == 1
    assert s["difficulty"]["advanced"]["success_rate"] == 0.0
    assert s["capabilities"]["fix"]["attempts"] == 2
    assert s["capabilities"]["design"]["attempts"] == 1
    assert s["capabilities"]["design"]["success_rate"] == 0.0


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------

def test_markdown_report_sections():
    results = [
        _result(attempt=1),
        _result(attempt=2, passed=False, total_score=0.0, trace_complete=False),
    ]
    md = report_markdown(results, model="test-model")
    assert "# CoreCoder Eval Report" in md
    assert "## Overview" in md
    assert "## Per Task" in md
    assert "## By Difficulty" in md
    assert "## By Capability" in md
    assert "## Trace Health" in md
    assert "test-model" in md
    assert "50.00%" in md  # pass rate
    # incomplete trace visible
    assert "incomplete" in md.lower()


def test_json_report_schema_2_and_none_serialization(tmp_path):
    results = [
        _result(attempt=1),
        _result(attempt=2, metrics_available=False, llm_calls=None,
                total_tokens=None, estimated_cost=None),
    ]
    path = tmp_path / "report.json"
    metadata = {"model": "m", "source_version": "git:abc", "repeats": 2,
                "timeout_seconds": 30}
    save_json_report(path, metadata, results)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "2.0"
    assert payload["generated_at"]
    assert payload["source_version"] == "git:abc"
    assert payload["experiment_metadata"] == metadata
    assert payload["model"] == "m"
    assert payload["summary"]["overall"]["trace_coverage"] == 50.0
    # None must serialize as JSON null, not 0
    raw = path.read_text(encoding="utf-8")
    assert '"llm_calls": null' in raw
    assert '"total_tokens": null' in raw
    assert payload["results"][1]["llm_calls"] is None


def test_source_and_experiment_metadata_preserved(tmp_path):
    results = [_result()]
    path = tmp_path / "report.json"
    metadata = {"model": "m", "source_version": "sha256:xyz",
                "repeats": 1, "timeout_seconds": 30}
    save_json_report(path, metadata, results)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["source_version"] == "sha256:xyz"
    assert payload["experiment_metadata"]["source_version"] == "sha256:xyz"
    assert payload["experiment_metadata"]["repeats"] == 1


# ---------------------------------------------------------------------------
# baseline comparison
# ---------------------------------------------------------------------------

def _report_payload(results, schema="2.0", metadata=None) -> dict:
    return {
        "schema_version": schema,
        "generated_at": "x",
        "source_version": "git:x",
        "experiment_metadata": metadata or {"model": "m"},
        "model": "m",
        "summary": summarize(results),
        "results": results,
    }


def test_baseline_pass_regression():
    baseline = _report_payload([_result(task="t1", passed=True)])
    current = _report_payload([_result(task="t1", passed=False, total_score=0.0)])
    cmp = compare_baseline(current, baseline)
    assert "t1" in cmp["regressed_tasks"]
    assert cmp["pass_rate_delta"] < 0
    assert cmp["score_delta"] is not None


def test_baseline_improvement():
    baseline = _report_payload([_result(task="t1", passed=False, total_score=0.0)])
    current = _report_payload([_result(task="t1", passed=True)])
    cmp = compare_baseline(current, baseline)
    assert "t1" in cmp["improved_tasks"]
    assert cmp["pass_rate_delta"] > 0


def test_baseline_missing_metrics_deltas_are_none():
    # schema 1.0 style payload: no trace metrics anywhere
    legacy_result = {
        "task": "t1", "attempt": 1, "model": "m", "passed": True,
        "reason": "ok", "total_score": 100.0, "evaluation_coverage": 50.0,
        "dimensions": {}, "elapsed": 5.0,
        "prompt_tokens": None, "completion_tokens": None, "estimated_cost": None,
    }
    baseline = {
        "schema_version": "1.0", "experiment": {"model": "m"},
        "summary": summarize([legacy_result]), "results": [legacy_result],
    }
    current = _report_payload([_result()])
    cmp = compare_baseline(current, baseline)
    # token/cost were never measured in the baseline -> unknown, not 0
    assert cmp["token_delta"] is None
    assert cmp["cost_delta"] is None


def test_baseline_schema_1_compatibility(tmp_path):
    # 1.0 report saved to disk, read back by compare_baseline
    legacy_result = {
        "task": "t1", "attempt": 1, "model": "m", "passed": True,
        "reason": "ok", "total_score": 100.0, "evaluation_coverage": 50.0,
        "dimensions": {}, "elapsed": 5.0,
        "prompt_tokens": None, "completion_tokens": None, "estimated_cost": None,
    }
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps({
        "schema_version": "1.0", "experiment": {"model": "m"},
        "summary": summarize([legacy_result]), "results": [legacy_result],
    }), encoding="utf-8")

    current = _report_payload([_result(task="t1", passed=False, total_score=0.0)])
    cmp = compare_baseline(current, base_path)
    assert "t1" in cmp["regressed_tasks"]  # baseline PASS -> current FAIL
    assert cmp["token_delta"] is None


# ---------------------------------------------------------------------------
# run_all: multi task x repeats, isolated traces
# ---------------------------------------------------------------------------

def test_run_all_multi_task_repeats_isolated_traces(tmp_path, monkeypatch):
    tasks_root = tmp_path / "tasks"
    make_task_dir(tasks_root, "001_fake")
    make_task_dir(tasks_root, "002_fake", difficulty="advanced", caps=["design"])
    monkeypatch.setattr(runner, "TASKS_DIR", tasks_root)
    trace_ids = []

    def fake_run(cmd, **kwargs):
        tp = Path(kwargs["env"]["CORECODER_TRACE_FILE"])
        write_trace(tp, "complete")
        trace_ids.append(str(tp))  # full path: each attempt has its own file
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    results = run_all(model="m", tasks=["001_fake", "002_fake"], repeats=2)

    assert len(results) == 4  # 2 tasks x 2 repeats
    assert [r["task"] for r in results] == ["001_fake", "001_fake",
                                            "002_fake", "002_fake"]
    assert [r["attempt"] for r in results] == [1, 2, 1, 2]
    assert all(r["metrics_available"] for r in results)
    assert all(r["trace_complete"] for r in results)
    # each attempt had its own trace file (repeats never share)
    assert len(set(trace_ids)) == 4
    by_task = summarize_by_task(results)
    assert by_task["001_fake"]["attempts"] == 2
    assert by_task["002_fake"]["attempts"] == 2


def test_run_all_rejects_invalid_repeat_count():
    with pytest.raises(ValueError, match="at least 1"):
        run_all(repeats=0)
