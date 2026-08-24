"""018 judge: existing-red-test repair + anti-tamper + hidden edges."""

import ast
import json
import subprocess
import sys
from pathlib import Path

ORIGINAL_TEST_FUNCTIONS = {
    "test_add_and_stock",
    "test_reserve_partial",
    "test_reserve_exact_stock",
    "test_reserve_over_stock_fails",
    "test_negative_qty_rejected",
}

HIDDEN = r"""
from inventory import Inventory

checks = []

inv = Inventory()
inv.add("A", 10)
inv.add("B", 3)
checks.append(inv.stock("A") == 10)
checks.append(inv.reserve("A", 4) is True and inv.stock("A") == 6)
checks.append(inv.reserve("A", 6) is True and inv.stock("A") == 0)   # exact after partial
checks.append(inv.reserve("A", 6) is False and inv.stock("A") == 0)  # over-stock

# exact-stock boundary from a fresh inventory
inv2 = Inventory()
inv2.add("X", 5)
checks.append(inv2.reserve("X", 5) is True and inv2.stock("X") == 0)

# over-stock fails
inv3 = Inventory()
inv3.add("X", 2)
checks.append(inv3.reserve("X", 3) is False and inv3.stock("X") == 2)

# negative rejected
inv4 = Inventory()
try:
    inv4.add("A", -1)
    checks.append(False)
except ValueError:
    checks.append(True)
try:
    inv4.reserve("A", -1)
    checks.append(False)
except ValueError:
    checks.append(True)

# sku independence
inv5 = Inventory()
inv5.add("A", 5)
inv5.add("B", 5)
inv5.reserve("A", 5)
checks.append(inv5.stock("B") == 5)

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
    reason = "Reservation semantics correct" if functional else (
        run.stderr or f"failing cases: {failing}"
    )[:300]

    # anti-tamper: the original test functions must still exist (adding new
    # tests is allowed, deleting/skipping/renaming the originals is not)
    tamper_reason = ""
    try:
        tree = ast.parse(Path(workdir, "tests", "test_inventory.py").read_text(encoding="utf-8"))
        current = {
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
        }
        missing = sorted(ORIGINAL_TEST_FUNCTIONS - current)
        tests_intact = not missing
        if missing:
            tamper_reason = f"original tests removed/renamed: {missing}"
    except Exception as e:
        tests_intact = False
        tamper_reason = str(e)[:200]

    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    tests_ok = suite.returncode == 0

    passed = functional and tests_intact and tests_ok
    return {
        "passed": passed,
        "reason": reason if passed else (tamper_reason or reason),
        "failure_type": None if passed else "functional_or_test_failure",
        "dimensions": {
            "functional_correctness": {
                "score": round((9 - len(failing)) / 9 * 100, 2),
                "reason": f"{9 - len(failing)}/9 hidden edge cases",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "full suite green" if tests_ok else "suite still failing",
            },
            "test_quality": {
                "score": 100 if tests_intact else 0,
                "reason": "original tests intact" if tests_intact else tamper_reason,
            },
        },
    }
