"""Tests for repeatable evaluation metadata and JSON reporting."""

import json

import pytest

from eval.runner import (
    percentile,
    save_json_report,
    summarize,
)


def make_result(task, attempt, passed, elapsed, score=100, failure_type=None):
    return {
        "run_id": f"{task}-{attempt}",
        "task": task,
        "attempt": attempt,
        "model": "test-model",
        "difficulty": "advanced" if task == "task-b" else "basic",
        "capabilities": ["search", "reasoning"] if task == "task-a" else ["reasoning"],
        "passed": passed,
        "reason": "ok" if passed else "failed",
        "failure_type": failure_type,
        "total_score": score,
        "evaluation_coverage": 50,
        "dimensions": {},
        "elapsed": elapsed,
        "metrics_available": True,
        "trace_complete": True,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150,
        "llm_calls": 4,
        "tool_calls": 8,
        "estimated_cost": 0.01,
        "output_tail": "",
    }


def test_percentile_uses_linear_interpolation():
    assert percentile([], 50) is None
    assert percentile([1], 95) == 1
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 95) == 3.85


def test_summary_groups_repeated_attempts():
    results = [
        make_result("task-a", 1, True, 1.0),
        make_result("task-a", 2, False, 3.0, 0, "timeout"),
        make_result("task-b", 1, True, 2.0),
    ]

    summary = summarize(results)

    assert summary["overall"]["attempts"] == 3
    assert summary["overall"]["success_rate"] == 66.67
    assert summary["overall"]["elapsed_p50"] == 2.0
    assert summary["overall"]["failure_types"] == {"timeout": 1}
    assert summary["tasks"]["task-a"]["success_rate"] == 50
    assert summary["tasks"]["task-a"]["elapsed_p95"] == 2.9
    assert summary["difficulty"]["basic"]["attempts"] == 2
    assert summary["difficulty"]["advanced"]["success_rate"] == 100
    assert summary["capabilities"]["reasoning"]["attempts"] == 3
    assert summary["capabilities"]["search"]["attempts"] == 2


def test_json_report_contains_metadata_summary_and_attempts(tmp_path):
    results = [make_result("task-a", 1, True, 1.0)]
    metadata = {"model": "test-model", "source_version": "sha256:abc"}
    path = tmp_path / "reports" / "result.json"

    save_json_report(path, metadata, results)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "2.0"
    assert payload["experiment_metadata"] == metadata
    assert payload["model"] == "test-model"
    assert payload["generated_at"]
    assert payload["summary"]["overall"]["success_rate"] == 100
    assert payload["results"][0]["attempt"] == 1


def test_run_all_rejects_invalid_repeat_count():
    from eval.runner import run_all

    with pytest.raises(ValueError, match="at least 1"):
        run_all(repeats=0)
