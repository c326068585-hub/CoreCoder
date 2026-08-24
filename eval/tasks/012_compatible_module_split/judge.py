import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> dict:
    root = Path(workdir)
    formatter = root / "formatters.py"
    reporting = (root / "reporting.py").read_text()
    structure_ok = formatter.exists() and "def format_currency" not in reporting and "def format_date" not in reporting
    code = """
from datetime import date
from reporting import build_report, format_currency, format_date
assert format_currency(1234.5) == '$1,234.50'
assert format_date(date(2025,1,2)) == '2025-01-02'
assert build_report('Revenue', 1234.5, date(2025,1,2)) == 'Revenue: $1,234.50 on 2025-01-02'
print('ok')
"""
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=workdir, capture_output=True, text=True
    )
    functional = run.returncode == 0 and "ok" in run.stdout
    passed = functional and structure_ok
    reason = "Module split preserves the public API" if passed else (
        run.stderr or "Formatting was not cleanly moved to formatters.py"
    )[:300]
    return {
        "passed": passed, "reason": reason,
        "failure_type": None if passed else "compatibility_or_structure_failure",
        "dimensions": {
            "functional_correctness": {"score": 100 if functional else 0, "reason": reason},
            "regression_safety": {"score": 100 if functional else 0, "reason": "Legacy imports and output checked"},
            "change_scope": {"score": 100 if structure_ok else 0, "reason": "Implementations must move without duplication"},
        },
    }
