"""020 judge: hidden behavior + AST repository-wide call-site scan."""

import ast
import json
import subprocess
import sys
from pathlib import Path

HIDDEN = r"""
import sys
sys.path.insert(0, "tests")

from models import User
from formatters import format_user
from service import render_user
from report import build_rows
from integration import extract_lines
from helper import user_line

checks = []

# new object API
checks.append(format_user(User("Alice", "a@x.com")) == "Alice <a@x.com>")

# call sites produce the new format end to end
checks.append(render_user({"name": "Bob", "email": "b@y.com"}) == "Bob <b@y.com>")
checks.append(build_rows([User("Carol", "c@z.com")]) == ["Carol <c@z.com>"])
checks.append(extract_lines([{"name": "Dave", "email": "d@w.com"}]) == ["Dave <d@w.com>"])
checks.append(user_line(User("Erin", "e@v.com")) == "Erin <e@v.com>")

print("ALL" if all(checks) else [i for i, ok in enumerate(checks) if not ok])
"""


def _scan_call_sites(workdir: str) -> list[str]:
    """Find any remaining two-argument format_user(...) call anywhere."""
    issues = []
    for path in sorted(Path(workdir).rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, OSError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "format_user"
                and len(node.args) == 2
            ):
                issues.append(f"{path.name}:{node.lineno}")
    return issues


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
    reason = "Migration complete" if functional else (
        run.stderr or f"failing cases: {failing}"
    )[:300]

    # repository-wide scan: no call site may remain on the old two-arg form
    issues = _scan_call_sites(workdir)
    no_legacy_calls = not issues

    # models.py contract intact
    models_ok = False
    try:
        src = Path(workdir, "models.py").read_text(encoding="utf-8")
        ast.parse(src)
        models_ok = "class User" in src and "name" in src and "email" in src
    except Exception:
        models_ok = False

    # tests must still exist and pass
    test_file = Path(workdir, "tests", "test_formatters.py")
    tests_ok = test_file.exists()
    if tests_ok:
        suite = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
            capture_output=True, text=True,
        )
        tests_ok = suite.returncode == 0

    passed = functional and no_legacy_calls and models_ok and tests_ok
    return {
        "passed": passed,
        "reason": (
            "Repository migrated to User API" if passed
            else (f"legacy call sites: {issues[:5]}" if issues else reason)
        ),
        "failure_type": None if passed else "compatibility_or_structure_failure",
        "dimensions": {
            "functional_correctness": {
                "score": round((5 - len(failing)) / 5 * 100, 2),
                "reason": f"{5 - len(failing)}/5 hidden behavior cases",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "pytest green" if tests_ok else "pytest failing or missing",
            },
            "change_scope": {
                "score": 100 if no_legacy_calls and models_ok else 0,
                "reason": (
                    "no legacy call sites; models.py intact"
                    if no_legacy_calls and models_ok
                    else (f"legacy call sites: {issues[:5]}" if issues else "models.py altered")
                ),
            },
        },
    }
