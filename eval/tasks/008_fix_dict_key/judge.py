"""008 judge (hardened): hidden dict-key verification."""

import subprocess
import sys

HIDDEN = (
    "from config import settings; "
    "assert settings['debug_mode'] is True; "
    "assert settings['host'] == 'localhost'; "
    "print('OK')"
)


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "config.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "Debug mode: ON" in run.stdout

    hidden = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    func_ok = hidden.returncode == 0 and "OK" in hidden.stdout

    passed = out_ok and func_ok
    reason = "debug_mode key read correctly" if passed else (
        run.stderr or hidden.stderr
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if func_ok else 0,
                "reason": "hidden settings['debug_mode'] check",
            },
            "regression_safety": {
                "score": 100 if out_ok else 0,
                "reason": "config.py prints Debug mode: ON",
            },
        },
    }
