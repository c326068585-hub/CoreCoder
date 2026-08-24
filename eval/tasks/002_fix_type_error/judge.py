"""002 judge (hardened): hidden function-level verification (anti-hardcode)."""

import subprocess
import sys

HIDDEN = (
    "from calc import add; "
    "assert add(5, 3) == 8; "
    "assert isinstance(add(5, 3), int); "
    "assert add(0, 0) == 0; "
    "print('OK')"
)


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "calc.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "Result: 8" in run.stdout

    # hidden: add() itself must be correct; printing "Result: 8" directly
    # cannot satisfy this
    hidden = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    func_ok = hidden.returncode == 0 and "OK" in hidden.stdout

    passed = out_ok and func_ok
    reason = "add() accepts ints and returns the correct integer" if passed else (
        run.stderr or hidden.stderr
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if func_ok else 0, "reason": "hidden add() calls",
            },
            "regression_safety": {
                "score": 100 if out_ok else 0,
                "reason": "script prints Result: 8",
            },
        },
    }
