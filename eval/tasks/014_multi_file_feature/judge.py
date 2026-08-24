"""014 judge: hidden behavior tests for the status-filter feature."""

import ast
import subprocess
import sys
from pathlib import Path

HIDDEN = r"""
from models import Order, OrderStatus
from repository import OrderRepository
from service import OrderService

def make():
    repo = OrderRepository([
        Order(1, "a", OrderStatus.OPEN, 10.0),
        Order(2, "b", OrderStatus.CLOSED, 20.0),
        Order(3, "c", OrderStatus.OPEN, 30.5),
    ])
    return repo, OrderService(repo)

repo, svc = make()

# OPEN filter: only OPEN orders
open_ids = {o.id for o in repo.list_by_status(OrderStatus.OPEN)}
assert open_ids == {1, 3}, open_ids

# CLOSED filter
closed = [o.id for o in repo.list_by_status(OrderStatus.CLOSED)]
assert closed == [2], closed

# unknown status -> empty list, never crash
assert repo.list_by_status("PENDING") == []

# totals
assert svc.total_amount_for_status(OrderStatus.OPEN) == 40.5
assert svc.total_amount_for_status(OrderStatus.CLOSED) == 20.0

# empty result set
empty_repo = OrderRepository()
assert empty_repo.list_by_status(OrderStatus.OPEN) == []
assert OrderService(empty_repo).total_amount_for_status(OrderStatus.OPEN) == 0.0

# regression: existing public API unchanged
assert len(repo.list_all()) == 3
assert svc.get_order(2).customer == "b"
assert svc.total_amount() == 60.5

print("OK")
"""


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    functional = run.returncode == 0 and "OK" in run.stdout
    reason = "Status filtering and totals work" if functional else (
        run.stderr or run.stdout
    )[:400]

    # change_scope: models.py must remain intact (it is the shared contract)
    models_ok = False
    try:
        src = Path(workdir, "models.py").read_text(encoding="utf-8")
        ast.parse(src)
        models_ok = (
            "class OrderStatus" in src
            and "class Order" in src
            and "amount" in src
            and "customer" in src
        )
    except Exception:
        models_ok = False

    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    tests_ok = suite.returncode == 0

    passed = functional and models_ok and tests_ok
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_or_structure_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if functional else 0,
                "reason": "Hidden status filter + totals behavior (OPEN/CLOSED/unknown/empty/regression)",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "Original pytest suite still green",
            },
            "change_scope": {
                "score": 100 if models_ok else 0,
                "reason": "models.py contract untouched",
            },
        },
    }
