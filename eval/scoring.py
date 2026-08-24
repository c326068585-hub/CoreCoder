"""Structured, backwards-compatible scoring for evaluation judges."""

from __future__ import annotations

from typing import Any


DIMENSION_WEIGHTS = {
    "functional_correctness": 0.50,
    "regression_safety": 0.20,
    "change_scope": 0.15,
    "test_quality": 0.15,
}


def _dimension(value: Any, default_reason: str = "") -> dict:
    if isinstance(value, (int, float)):
        return {
            "score": float(value), "max_score": 100.0,
            "reason": default_reason, "evaluated": True,
        }
    if not isinstance(value, dict):
        return {
            "score": None, "max_score": 100.0,
            "reason": "Not evaluated", "evaluated": False,
        }

    evaluated = value.get("evaluated", value.get("score") is not None)
    score = value.get("score") if evaluated else None
    max_score = float(value.get("max_score", 100.0))
    if max_score <= 0:
        raise ValueError("dimension max_score must be greater than zero")
    if score is not None:
        score = max(0.0, min(float(score), max_score))
    return {
        "score": score,
        "max_score": max_score,
        "reason": str(value.get("reason", default_reason or "")),
        "evaluated": bool(evaluated),
    }


def normalize_judge_result(raw: Any) -> dict:
    """Normalize legacy ``(passed, reason)`` and structured judge results."""
    if isinstance(raw, tuple) and len(raw) == 2:
        passed, reason = bool(raw[0]), str(raw[1])
        dimensions = {
            "functional_correctness": _dimension({
                "score": 100 if passed else 0, "reason": reason,
            })
        }
        for name in DIMENSION_WEIGHTS:
            if name != "functional_correctness":
                dimensions[name] = _dimension(None)
        result = {
            "passed": passed, "reason": reason, "dimensions": dimensions,
            "failure_type": None if passed else "functional_failure",
            "details": {}, "protocol": "legacy-adapter",
        }
    elif isinstance(raw, dict):
        passed = bool(raw.get("passed", False))
        reason = str(raw.get("reason", ""))
        supplied = raw.get("dimensions", {})
        if not isinstance(supplied, dict):
            raise ValueError("judge dimensions must be an object")
        result = {
            "passed": passed,
            "reason": reason,
            "dimensions": {
                name: _dimension(supplied.get(name))
                for name in DIMENSION_WEIGHTS
            },
            "failure_type": raw.get("failure_type"),
            "details": raw.get("details", {}),
            "protocol": str(raw.get("protocol", "structured-v1")),
        }
    else:
        raise TypeError("judge must return (passed, reason) or a structured dict")

    evaluated_weight = 0.0
    weighted_score = 0.0
    for name, weight in DIMENSION_WEIGHTS.items():
        dimension = result["dimensions"][name]
        if not dimension["evaluated"]:
            continue
        evaluated_weight += weight
        weighted_score += weight * dimension["score"] / dimension["max_score"]

    result["total_score"] = round(
        weighted_score / evaluated_weight * 100 if evaluated_weight else 0.0, 2
    )
    result["evaluation_coverage"] = round(evaluated_weight * 100, 2)
    return result


def failed_score(reason: str, failure_type: str) -> dict:
    return normalize_judge_result({
        "passed": False,
        "reason": reason,
        "failure_type": failure_type,
        "dimensions": {
            "functional_correctness": {"score": 0, "reason": reason}
        },
    })
