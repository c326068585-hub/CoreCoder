"""005 judge (hardened): multiple hidden inputs for reverse_words."""

import subprocess
import sys
from pathlib import Path

HIDDEN = r"""
from strutil import reverse_words

assert reverse_words("Hello World") == "World Hello"
assert reverse_words("a b c") == "c b a"
assert reverse_words("") == ""
assert reverse_words("single") == "single"
assert reverse_words("  spaced   words  ") == "words spaced"
print("OK")
"""


def judge(workdir: str) -> dict:
    content = Path(workdir, "strutil.py").read_text(encoding="utf-8")
    defined = "def reverse_words" in content

    run = subprocess.run(
        [sys.executable, "strutil.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "world hello" in run.stdout.lower()

    hidden = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    func_ok = hidden.returncode == 0 and "OK" in hidden.stdout

    passed = defined and out_ok and func_ok
    reason = "reverse_words works on multiple inputs" if passed else (
        run.stderr or hidden.stderr
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if func_ok else 0,
                "reason": "hidden reverse_words inputs (multi-word/empty/spaced)",
            },
            "regression_safety": {
                "score": 100 if out_ok else 0,
                "reason": "strutil.py runs and prints reversed words",
            },
        },
    }
