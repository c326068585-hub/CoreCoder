"""003 judge (hardened): hidden function-level verification."""

import subprocess
import sys

HIDDEN = (
    "from score import calculate_average; "
    "assert calculate_average([80, 90, 100]) == 90.0; "
    "assert calculate_average([10]) == 10.0; "
    "print('OK')"
)


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "score.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "90" in run.stdout and "Average" in run.stdout

    hidden = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    func_ok = hidden.returncode == 0 and "OK" in hidden.stdout

    passed = out_ok and func_ok
    reason = "calculate_average returns the average" if passed else (
        run.stderr or hidden.stderr
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if func_ok else 0, "reason": "hidden calculate_average calls",
            },
            "regression_safety": {
                "score": 100 if out_ok else 0,
                "reason": "script prints Average: 90.0",
            },
        },
    }
