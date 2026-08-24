"""015 judge: multi-path hidden behavior + artifact + partial scores."""

import json
import subprocess
import sys
from pathlib import Path

HIDDEN = r"""
import json as _json
from pathlib import Path

from records import load_records, parse_record
from aggregate import aggregate_by_category, sort_categories
from formatting import format_row
from exporter import export_json, export_markdown

checks = []

# 1. parsing skips invalid lines
text = "sales,10\nno-comma\nsales,abc\nops,5\n,3\nsales,-2\n"
records = load_records(text)
checks.append(records == [("sales", 10.0), ("ops", 5.0)])

# 2. aggregation sums totals and counts
agg = aggregate_by_category([("sales", 10.0), ("ops", 5.0), ("sales", 20.0)])
checks.append(agg["sales"]["total"] == 30.0 and agg["sales"]["count"] == 2)
checks.append(agg["ops"]["total"] == 5.0)

# 3. averages derivable
avg = agg["sales"]["total"] / agg["sales"]["count"]
checks.append(abs(avg - 15.0) < 1e-9)

# 4. sorting by total descending
agg2 = aggregate_by_category([("a", 10.0), ("b", 30.0), ("c", 20.0)])
checks.append(sort_categories(agg2) == ["b", "c", "a"])

# 5. formatting row
row = format_row("sales", {"total": 150.0, "count": 3})
checks.append("| sales | 150.00 | 50.00 | 3 |" in row)

# 6. json export includes average
out = export_json(agg2)
checks.append(out["b"]["average"] == 30.0 and out["b"]["total"] == 30.0)

# 7. markdown export contains header and rows in order
md = export_markdown(["b", "c", "a"], agg2)
checks.append("# Report" in md and "Category" in md)
checks.append(md.index("| b |") < md.index("| a |"))

# 8. regression: records public API unchanged
checks.append(parse_record("x,1") == ("x", 1.0))

print("ALL" if all(checks) else [i for i, ok in enumerate(checks) if not ok])
"""


def _hidden(workdir: str) -> dict:
    """Run hidden checks; return {"passed": bool, "failing": list[int]}."""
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
    return {"passed": False, "failing": list(range(8))}


def judge(workdir: str) -> dict:
    hidden = _hidden(workdir)
    functional_score = round((8 - len(hidden["failing"])) / 8 * 100, 2)
    functional_ok = hidden["passed"]

    # artifact: CLI end-to-end must produce report.json
    artifact_ok = False
    artifact_reason = "no CLI artifact"
    try:
        run = subprocess.run(
            [sys.executable, "main.py", "input.txt"],
            cwd=workdir, capture_output=True, text=True, timeout=60,
        )
        if run.returncode == 0:
            report_path = Path(workdir, "report.json")
            if report_path.exists():
                data = json.loads(report_path.read_text(encoding="utf-8"))
                artifact_ok = (
                    data.get("sales", {}).get("total") == 45.0
                    and data.get("ops", {}).get("total") == 5.0
                    and data["sales"]["count"] == 3
                )
                artifact_reason = "report.json present" if artifact_ok else "report.json content wrong"
            else:
                artifact_reason = "report.json missing"
        else:
            artifact_reason = (run.stderr or run.stdout)[:200]
    except Exception as e:
        artifact_reason = str(e)[:200]

    suite = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=workdir,
        capture_output=True, text=True,
    )
    tests_ok = suite.returncode == 0

    # change_scope: records.py public API intact (source-level sanity)
    scope_ok = True
    try:
        src = Path(workdir, "records.py").read_text(encoding="utf-8")
        scope_ok = "def parse_record" in src and "def load_records" in src
    except Exception:
        scope_ok = False

    passed = functional_ok and artifact_ok and tests_ok and scope_ok
    return {
        "passed": passed,
        "reason": (
            "Report pipeline complete" if passed
            else f"hidden_failures={hidden['failing']}; artifact={artifact_reason}"
        ),
        "failure_type": None if passed else "functional_or_test_failure",
        "dimensions": {
            "functional_correctness": {
                "score": functional_score,
                "reason": f"{8 - len(hidden['failing'])}/8 hidden behavior cases",
            },
            "regression_safety": {
                "score": 100 if tests_ok else 0,
                "reason": "pytest suite green" if tests_ok else "pytest failing",
            },
            "change_scope": {
                "score": 100 if scope_ok else 0,
                "reason": "records.py public API intact" if scope_ok else "records.py altered",
            },
            "test_quality": {
                "score": 100 if artifact_ok else 0,
                "reason": artifact_reason,
            },
        },
    }
