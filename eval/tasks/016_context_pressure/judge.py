"""016 judge: hidden precedence-combination behavior tests."""

import json
import subprocess
import sys
from pathlib import Path

HIDDEN = r"""
import sys
sys.path.insert(0, ".")
from app.config import load_config

checks = []

# 1. nothing set -> config file beats defaults
cfg = load_config(cli_overrides={}, env={})
checks.append(cfg["endpoint"] == "http://file/api")
checks.append(cfg["retries"] == "7")
checks.append(cfg["log_level"] == "warn")   # file beats default
checks.append(cfg["cache_size"] == "256")

# 2. env beats config file
cfg = load_config(cli_overrides={}, env={"APP_ENDPOINT": "http://env/api"})
checks.append(cfg["endpoint"] == "http://env/api")

# 3. env beats file for another key
cfg = load_config(cli_overrides={}, env={"APP_RETRIES": "9"})
checks.append(cfg["retries"] == "9")

# 4. CLI beats env
cfg = load_config(cli_overrides={"endpoint": "http://cli/api"},
                  env={"APP_ENDPOINT": "http://env/api"})
checks.append(cfg["endpoint"] == "http://cli/api")

# 5. CLI beats file (no env)
cfg = load_config(cli_overrides={"endpoint": "http://cli/api"}, env={})
checks.append(cfg["endpoint"] == "http://cli/api")

# 6. CLI beats env for retries
cfg = load_config(cli_overrides={"retries": "1"}, env={"APP_RETRIES": "9"})
checks.append(cfg["retries"] == "1")

# 7. CLI timeout beats env timeout
cfg = load_config(cli_overrides={"timeout": "2"}, env={"APP_TIMEOUT": "4"})
checks.append(cfg["timeout"] == "2")

# 8. env log_level beats file
cfg = load_config(cli_overrides={}, env={"APP_LOG_LEVEL": "debug"})
checks.append(cfg["log_level"] == "debug")

print("ALL" if all(checks) else [i for i, ok in enumerate(checks) if not ok])
"""


def _hidden(workdir: str) -> dict:
    run = subprocess.run(
        [sys.executable, "-c", HIDDEN], cwd=workdir, capture_output=True, text=True
    )
    out = run.stdout.strip()
    if run.returncode == 0 and out == "ALL":
        return {"passed": True, "failing": []}
    if out.startswith("["):
        try:
            return {"passed": False, "failing": json.loads(out)}
        except json.JSONDecodeError:
            pass
    return {"passed": False, "failing": list(range(12))}


def judge(workdir: str) -> dict:
    hidden = _hidden(workdir)
    functional_score = round((12 - len(hidden["failing"])) / 12 * 100, 2)
    functional_ok = hidden["passed"]

    # change_scope: public config API + handlers intact
    scope_ok = True
    scope_reason = "public API intact"
    try:
        src = Path(workdir, "app", "config.py").read_text(encoding="utf-8")
        for symbol in ("def load_config", "DEFAULTS", "ENV_PREFIX", "CONFIG_FILE"):
            if symbol not in src:
                scope_ok = False
                scope_reason = f"missing {symbol} in app/config.py"
        for handler in ("report_handler", "user_handler", "audit_handler"):
            if not (Path(workdir, "app", "handlers", f"{handler}.py")).exists():
                scope_ok = False
                scope_reason = f"handler {handler} removed"
    except Exception as e:
        scope_ok = False
        scope_reason = str(e)[:200]

    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    tests_ok = suite.returncode == 0

    passed = functional_ok and scope_ok and tests_ok
    return {
        "passed": passed,
        "reason": (
            "Precedence follows docs" if passed
            else f"hidden_failures={hidden['failing']}; scope={scope_reason}"
        ),
        "failure_type": None if passed else "functional_or_structure_failure",
        "dimensions": {
            "functional_correctness": {
                "score": functional_score,
                "reason": f"{12 - len(hidden['failing'])}/12 precedence combinations",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "pytest green" if tests_ok else "pytest failing",
            },
            "change_scope": {
                "score": 100 if scope_ok else 0,
                "reason": scope_reason,
            },
        },
    }
