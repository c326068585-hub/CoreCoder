"""007 judge (hardened): hidden pagination edge cases."""

import subprocess
import sys

HIDDEN = r"""
from teams import get_page

items = list(range(25))

assert get_page(items, 1, 10) == items[0:10]
assert get_page(items, 2, 10) == items[10:20]
assert get_page(items, 3, 10) == items[20:25]
assert get_page(items, 99, 10) == []
assert get_page([], 1, 10) == []
print("OK")
"""


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "teams.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "first item: 0" in run.stdout and "length: 10" in run.stdout

    hidden = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    func_ok = hidden.returncode == 0 and "OK" in hidden.stdout

    passed = out_ok and func_ok
    reason = "Pagination boundary correct" if passed else (
        run.stderr or hidden.stderr
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if func_ok else 0,
                "reason": "hidden pagination edges (page1/2/3, out-of-range, empty)",
            },
            "regression_safety": {
                "score": 100 if out_ok else 0,
                "reason": "teams.py prints first item 0 and length 10",
            },
        },
    }
