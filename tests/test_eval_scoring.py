"""Tests for backwards-compatible structured eval scoring."""

from eval.runner import report
from eval.scoring import failed_score, normalize_judge_result


def test_legacy_passing_judge_is_adapted_without_inventing_scores():
    result = normalize_judge_result((True, "works"))

    assert result["passed"] is True
    assert result["total_score"] == 100
    assert result["evaluation_coverage"] == 50
    assert result["dimensions"]["functional_correctness"]["score"] == 100
    assert result["dimensions"]["regression_safety"]["evaluated"] is False


def test_legacy_failure_gets_functional_failure_type():
    result = normalize_judge_result((False, "broken"))

    assert result["passed"] is False
    assert result["total_score"] == 0
    assert result["failure_type"] == "functional_failure"


def test_structured_judge_computes_weighted_score_and_coverage():
    result = normalize_judge_result({
        "passed": True,
        "reason": "mostly good",
        "dimensions": {
            "functional_correctness": {"score": 80, "max_score": 100},
            "regression_safety": {"score": 100, "max_score": 100},
        },
    })

    assert result["evaluation_coverage"] == 70
    assert result["total_score"] == 85.71
    assert result["dimensions"]["change_scope"]["evaluated"] is False


def test_dimension_scores_are_clamped():
    result = normalize_judge_result({
        "passed": True,
        "dimensions": {
            "functional_correctness": {"score": 120, "max_score": 100},
        },
    })
    assert result["dimensions"]["functional_correctness"]["score"] == 100


def test_failed_score_uses_structured_protocol():
    result = failed_score("timed out", "timeout")
    assert result["passed"] is False
    assert result["failure_type"] == "timeout"
    assert result["total_score"] == 0


def test_report_includes_dimension_summary():
    result = {
        "task": "001",
        **normalize_judge_result((True, "works")),
        "elapsed": 1.2,
        "output_tail": "",
    }

    text = report([result])

    assert "Average score: 100.0/100" in text
    assert "Average scoring coverage: 50.0%" in text
    assert "functional_correctness: 100.0/100" in text
    assert "regression_safety: not evaluated" in text
