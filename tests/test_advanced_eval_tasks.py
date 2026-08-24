"""Validation for advanced eval fixtures and their hidden judges."""

import shutil
from pathlib import Path

from eval.runner import TASKS_DIR, load_judge, load_task_metadata
from eval.scoring import normalize_judge_result


def prepare(tmp_path, task_name):
    task = TASKS_DIR / task_name
    workdir = tmp_path / task_name
    shutil.copytree(task / "setup", workdir)
    return task, workdir


def assert_passes(task, workdir):
    result = normalize_judge_result(load_judge(task / "judge.py")(str(workdir)))
    assert result["passed"], result["reason"]


def test_all_twenty_tasks_have_valid_metadata():
    task_dirs = [
        path for path in TASKS_DIR.iterdir()
        if path.is_dir() and (path / "instruction.txt").exists()
    ]
    assert len(task_dirs) == 20
    for task in task_dirs:
        metadata = load_task_metadata(task)
        assert metadata["difficulty"] in {"basic", "advanced", "intermediate", "long"}
        assert metadata["capabilities"]
        assert isinstance(metadata.get("requires_new_tests"), bool)
        assert metadata.get("timeout_seconds", 0) > 0


def test_cross_file_root_cause_reference_fix(tmp_path):
    task, workdir = prepare(tmp_path, "009_cross_file_root_cause")
    path = workdir / "repository.py"
    path.write_text(path.read_text().replace('row["customer_id"]', 'row["id"]'))
    assert_passes(task, workdir)


def test_silent_pricing_reference_fix(tmp_path):
    task, workdir = prepare(tmp_path, "010_silent_pricing_bug")
    path = workdir / "pricing.py"
    path.write_text(path.read_text().replace("subtotal - 10", "subtotal * 0.90"))
    assert_passes(task, workdir)


def test_vague_notification_reference_fix(tmp_path):
    task, workdir = prepare(tmp_path, "011_vague_notification_bug")
    path = workdir / "notifications.py"
    path.write_text(path.read_text().replace(
        "if preferences.email_opt_out:",
        "if not preferences.email_opt_out:",
    ))
    assert_passes(task, workdir)


def test_compatible_module_split_reference_fix(tmp_path):
    task, workdir = prepare(tmp_path, "012_compatible_module_split")
    (workdir / "formatters.py").write_text(
        "from datetime import date\n\n"
        "def format_currency(value):\n    return f'${value:,.2f}'\n\n"
        "def format_date(value):\n"
        "    if not isinstance(value, date):\n"
        "        raise TypeError('value must be a date')\n"
        "    return value.isoformat()\n"
    )
    (workdir / "reporting.py").write_text(
        "from formatters import format_currency, format_date\n\n"
        "def build_report(name, amount, created):\n"
        "    return f\"{name}: {format_currency(amount)} on {format_date(created)}\"\n"
    )
    assert_passes(task, workdir)


def test_fix_with_regression_test_reference_fix(tmp_path):
    task, workdir = prepare(tmp_path, "013_fix_with_regression_test")
    cache = workdir / "cache.py"
    cache.write_text(cache.read_text().replace(
        "if self._values.get(key):",
        "if key in self._values:",
    ))
    tests = workdir / "test_cache.py"
    tests.write_text(tests.read_text() + """

def test_zero_value_is_cached():
    cache = Cache()
    calls = []
    loader = lambda: calls.append(1) or 0
    assert cache.get("zero", loader) == 0
    assert cache.get("zero", loader) == 0
    assert len(calls) == 1
""")
    assert_passes(task, workdir)
