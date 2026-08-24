"""001 judge (hardened): hidden import verification + no leftover broken import."""

import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "main.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "Hello, World!" in run.stdout

    # hidden: utils must expose greet and it must produce the expected result
    hidden = subprocess.run(
        [sys.executable, "-c",
         "from utils import greet; assert greet('World') == 'Hello, World!'; print('OK')"],
        cwd=workdir, capture_output=True, text=True,
    )
    import_ok = hidden.returncode == 0 and "OK" in hidden.stdout

    # anti-hardcode: the broken import must actually be fixed in main.py
    try:
        src = Path(workdir, "main.py").read_text(encoding="utf-8")
        no_leftover = "halper" not in src and "greet" in src
    except Exception:
        no_leftover = False

    passed = out_ok and import_ok and no_leftover
    reason = "Import fixed and greet used correctly" if passed else (
        run.stderr or run.stdout or hidden.stderr
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if passed else 0, "reason": reason,
            },
            "regression_safety": {
                "score": 100 if out_ok else 0,
                "reason": "main.py runs and prints expected output",
            },
        },
    }
