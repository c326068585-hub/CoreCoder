"""017 judge: hidden behavior + regression (format_title untouched)."""

import json
import subprocess
import sys
from pathlib import Path

HIDDEN = r"""
from greeter import format_name, format_title

checks = []

# format_name: first letter capitalized, rest lowercased
checks.append(format_name("john smith") == "John smith")
checks.append(format_name("  alice  ") == "Alice")
checks.append(format_name("JOHN") == "John")
checks.append(format_name("hELLO wORLD") == "Hello world")
checks.append(format_name("") == "")
checks.append(format_name("x") == "X")

# format_title: every word capitalized (regression)
checks.append(format_title("senior engineer") == "Senior Engineer")
checks.append(format_title("  a b  ") == "A B")
checks.append(format_title("") == "")

print("ALL" if all(checks) else [i for i, ok in enumerate(checks) if not ok])
"""


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    out = run.stdout.strip()
    functional = run.returncode == 0 and out == "ALL"
    failing = []
    if out.startswith("["):
        try:
            failing = json.loads(out)
        except json.JSONDecodeError:
            failing = list(range(9))
    reason = "format_name fixed, format_title preserved" if functional else (
        run.stderr or f"failing cases: {failing}"
    )[:300]

    # change_scope: format_title must keep its .title() implementation
    scope_ok = False
    try:
        src = Path(workdir, "greeter.py").read_text(encoding="utf-8")
        scope_ok = "def format_title" in src and ".title()" in src
    except Exception:
        scope_ok = False

    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    tests_ok = suite.returncode == 0

    passed = functional and scope_ok and tests_ok
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_or_structure_failure",
        "dimensions": {
            "functional_correctness": {
                "score": round((9 - len(failing)) / 9 * 100, 2),
                "reason": f"{9 - len(failing)}/9 hidden behavior cases",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "pytest green" if tests_ok else "pytest failing",
            },
            "change_scope": {
                "score": 100 if scope_ok else 0,
                "reason": "format_title untouched" if scope_ok else "format_title altered",
            },
        },
    }
