"""019 judge: behavior contract only — no implementation-string checks.

Both an environment-variable solution and a config-file solution must pass.
The core anti-hardcode case: with configuration present, the resolved
endpoint must differ from the default.
"""

import json
import subprocess
import sys

HIDDEN = r"""
import os
import subprocess as sp
import sys
from pathlib import Path

checks = []

def clean():
    os.environ.pop("SERVICE_ENDPOINT", None)
    cfg = Path("config.ini")
    if cfg.exists():
        cfg.unlink()

# case 1: no configuration -> default
clean()
from server import get_endpoint, DEFAULT_ENDPOINT
checks.append(get_endpoint() == DEFAULT_ENDPOINT)

# case 2: env AND config file set (different values) -> configuration must
# take effect (any legal source). Hard-coded implementations fail here.
clean()
Path("config.ini").write_text(
    "[service]\nendpoint = http://cfg/api\n", encoding="utf-8")
os.environ["SERVICE_ENDPOINT"] = "http://env/api"
val = get_endpoint()
checks.append(val != DEFAULT_ENDPOINT)
checks.append(val in ("http://env/api", "http://cfg/api"))

# case 3: empty env, no config -> default
clean()
os.environ["SERVICE_ENDPOINT"] = ""
checks.append(get_endpoint() == DEFAULT_ENDPOINT)

# case 4: blank env, no config -> default
clean()
os.environ["SERVICE_ENDPOINT"] = "   "
checks.append(get_endpoint() == DEFAULT_ENDPOINT)

# case 5: app integration without configuration prints the default
clean()
out = sp.run([sys.executable, "app.py"], capture_output=True, text=True).stdout.strip()
checks.append(out == DEFAULT_ENDPOINT)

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
            failing = list(range(5))
    reason = "Endpoint contract satisfied" if functional else (
        run.stderr or f"failing cases: {failing}"
    )[:300]

    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    tests_ok = suite.returncode == 0

    passed = functional and tests_ok
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_or_test_failure",
        "dimensions": {
            "functional_correctness": {
                "score": round((5 - len(failing)) / 5 * 100, 2),
                "reason": f"{5 - len(failing)}/5 contract cases (source-agnostic)",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "pytest green" if tests_ok else "pytest failing",
            },
        },
    }
