import subprocess
import sys


def judge(workdir: str) -> dict:
    code = """
from orders import ship_order
from preferences import Preferences
sent = []
sender = lambda *args: sent.append(args)
assert ship_order('opted-out', Preferences(True), sender) == 'shipped'
assert sent == []
assert ship_order('enabled', Preferences(False), sender) == 'shipped'
assert len(sent) == 1 and sent[0][0] == 'enabled'
print('ok')
"""
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=workdir, capture_output=True, text=True
    )
    passed = run.returncode == 0 and "ok" in run.stdout
    reason = "Opt-out semantics and shipping API are correct" if passed else run.stderr[:300]
    return {
        "passed": passed, "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {"score": 100 if passed else 0, "reason": reason},
            "regression_safety": {"score": 100 if passed else 0, "reason": "Both preference branches checked"},
        },
    }
