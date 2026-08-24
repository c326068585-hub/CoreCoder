import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> dict:
    root = Path(workdir)
    tests = (root / "test_cache.py").read_text()
    test_count = tests.count("def test_")
    regression_present = test_count >= 2 and ("zero" in tests.lower() or "0" in tests)
    hidden = """
from cache import Cache
cache = Cache(); calls = []
def loader(): calls.append(1); return 0
assert cache.get('zero', loader) == 0
assert cache.get('zero', loader) == 0
assert len(calls) == 1
print('ok')
"""
    behavior = subprocess.run(
        [sys.executable, "-c", hidden], cwd=workdir, capture_output=True, text=True
    )
    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    functional = behavior.returncode == 0
    tests_pass = suite.returncode == 0
    passed = functional and regression_present and tests_pass
    reason = "Falsy values are cached and a regression test protects the fix" if passed else (
        behavior.stderr or suite.stdout[-300:] or "Regression test missing"
    )
    return {
        "passed": passed, "reason": reason,
        "failure_type": None if passed else "functional_or_test_failure",
        "dimensions": {
            "functional_correctness": {"score": 100 if functional else 0, "reason": "Hidden zero-value behavior"},
            "regression_safety": {"score": 100 if tests_pass else 0, "reason": "Complete suite execution"},
            "test_quality": {"score": 100 if regression_present else 0, "reason": "Requires a zero-value regression test"},
        },
    }
