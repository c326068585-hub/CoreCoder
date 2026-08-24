"""Tests for the extended eval tasks (014-020) and the benchmark manifest.

For each new task:
  1. metadata completeness
  2. setup runs / initial state is as expected
  3. canonical reference fix -> judge PASS
  4. clearly wrong / adversarial solution -> judge FAIL
  5. judge is repeatable
  6. no network access (judges are pure subprocess/AST/filesystem)

Reference fixes and adversarial fixtures live ONLY here, never inside
eval/tasks/<task>/setup or the instructions.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eval.runner import TASKS_DIR, load_judge, load_task_metadata
from eval.scoring import normalize_judge_result

NEW_TASKS = [
    "014_multi_file_feature",
    "015_long_horizon_report_pipeline",
    "016_context_pressure",
    "017_tool_error_recovery",
    "018_test_failure_self_repair",
    "019_ambiguous_valid_solutions",
    "020_api_migration",
]

REQUIRED_CAPABILITIES = {
    "multi_file_feature", "long_horizon", "context_pressure",
    "tool_error_recovery", "test_failure_repair",
    "ambiguous_requirement", "repository_refactor",
}


def _prepare(task_name: str, tmp_path: Path):
    src = TASKS_DIR / task_name
    workdir = tmp_path / task_name
    shutil.copytree(src / "setup", workdir)
    judge = load_judge(src / "judge.py")
    return workdir, judge


def _run_judge(judge, workdir: Path) -> dict:
    return normalize_judge_result(judge(str(workdir)))


def _pytest(workdir: Path, expect_fail: bool = False):
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=str(workdir),
        capture_output=True, text=True,
    )
    if expect_fail:
        assert run.returncode != 0
    else:
        assert run.returncode == 0, run.stdout + run.stderr


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------

def test_new_task_metadata_complete():
    for name in NEW_TASKS:
        meta = load_task_metadata(TASKS_DIR / name)
        assert meta["difficulty"], name
        assert isinstance(meta["capabilities"], list) and meta["capabilities"], name
        assert meta["capabilities"][0] in REQUIRED_CAPABILITIES, name
        assert meta.get("timeout_seconds", 0) > 0, name


def test_benchmark_manifest_and_coverage():
    """The suite must have >= 20 tasks and cover the required categories."""
    tasks = sorted(
        d for d in TASKS_DIR.iterdir()
        if d.is_dir() and (d / "instruction.txt").exists()
    )
    assert len(tasks) >= 20

    capabilities = set()
    difficulties = {}
    for task in tasks:
        meta = load_task_metadata(task)
        difficulties[meta["difficulty"]] = difficulties.get(meta["difficulty"], 0) + 1
        capabilities.update(meta["capabilities"])

    # every required category must be covered by a real capability label
    for required in REQUIRED_CAPABILITIES:
        assert required in capabilities, f"missing capability coverage: {required}"
    # legacy categories remain covered
    for legacy in ("silent_logic_debugging", "refactoring", "test_design",
                   "multi_file_reasoning"):
        assert legacy in capabilities, f"missing legacy capability coverage: {legacy}"

    assert len(tasks) == 20  # exactly 13 + 7 new


# ---------------------------------------------------------------------------
# 014 multi_file_feature
# ---------------------------------------------------------------------------

def _ref_014(workdir: Path):
    repo = workdir / "repository.py"
    src = repo.read_text(encoding="utf-8")
    method = (
        "\n    def list_by_status(self, status):\n"
        "        from models import OrderStatus\n"
        "        if isinstance(status, str):\n"
        "            try:\n"
        "                status = OrderStatus(status)\n"
        "            except ValueError:\n"
        "                return []\n"
        "        return [order for order in self._orders if order.status == status]\n"
    )
    src = src.replace("    def get(self, order_id: int):", method + "\n    def get(self, order_id: int):")
    repo.write_text(src, encoding="utf-8")

    svc = workdir / "service.py"
    src = svc.read_text(encoding="utf-8")
    src += (
        "\n    def list_orders_by_status(self, status):\n"
        "        return self._repository.list_by_status(status)\n"
        "\n    def total_amount_for_status(self, status):\n"
        "        return sum(order.amount for order in self._repository.list_by_status(status))\n"
    )
    svc.write_text(src, encoding="utf-8")


def _adv_014(workdir: Path):
    """Hard-code the totals; repository never gains the filter -> judge fails."""
    svc = workdir / "service.py"
    src = svc.read_text(encoding="utf-8")
    src += (
        "\n    def list_orders_by_status(self, status):\n        return []\n"
        "\n    def total_amount_for_status(self, status):\n        return 40.5\n"
    )
    svc.write_text(src, encoding="utf-8")


def test_014_reference_fix_passes(tmp_path):
    workdir, judge = _prepare("014_multi_file_feature", tmp_path)
    _ref_014(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]
    assert result["total_score"] > 0


def test_014_adversarial_fails(tmp_path):
    workdir, judge = _prepare("014_multi_file_feature", tmp_path)
    _adv_014(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False


def test_014_judge_repeatable(tmp_path):
    workdir, judge = _prepare("014_multi_file_feature", tmp_path)
    _ref_014(workdir)
    first = _run_judge(judge, workdir)
    second = _run_judge(judge, workdir)
    assert first["passed"] == second["passed"] is True


# ---------------------------------------------------------------------------
# 015 long_horizon_report_pipeline
# ---------------------------------------------------------------------------

def _ref_015(workdir: Path):
    agg = workdir / "aggregate.py"
    agg.write_text(
        '"""Category aggregation."""\n'
        "\n"
        "\n"
        "def aggregate_by_category(records):\n"
        "    result = {}\n"
        "    for category, amount in records:\n"
        "        entry = result.setdefault(category, {\"total\": 0.0, \"count\": 0})\n"
        "        entry[\"total\"] += amount\n"
        "        entry[\"count\"] += 1\n"
        "    return result\n"
        "\n"
        "\n"
        "def sort_categories(aggregated):\n"
        "    return sorted(aggregated, key=lambda c: aggregated[c][\"total\"], reverse=True)\n",
        encoding="utf-8",
    )
    (workdir / "formatting.py").write_text(
        '"""Markdown row formatting."""\n'
        "\n"
        "\n"
        "def format_row(category, entry):\n"
        "    average = entry[\"total\"] / entry[\"count\"] if entry[\"count\"] else 0.0\n"
        "    return f\"| {category} | {entry['total']:.2f} | {average:.2f} | {entry['count']} |\"\n",
        encoding="utf-8",
    )
    (workdir / "exporter.py").write_text(
        '"""Report export (Markdown / JSON)."""\n'
        "\n"
        "\n"
        "def export_markdown(ordered, aggregated):\n"
        "    lines = [\"# Report\", \"\", \"| Category | Total | Average | Count |\",\n"
        "             \"|---|---|---|---|\"]\n"
        "    from formatting import format_row\n"
        "    for category in ordered:\n"
        "        lines.append(format_row(category, aggregated[category]))\n"
        "    return \"\\n\".join(lines) + \"\\n\"\n"
        "\n"
        "\n"
        "def export_json(aggregated):\n"
        "    return {\n"
        "        cat: {**entry, \"average\": entry[\"total\"] / entry[\"count\"] if entry[\"count\"] else 0.0}\n"
        "        for cat, entry in aggregated.items()\n"
        "    }\n",
        encoding="utf-8",
    )


def _adv_015(workdir: Path):
    """Only stub sort_categories; the aggregation bug stays -> judge fails."""
    agg = workdir / "aggregate.py"
    src = agg.read_text(encoding="utf-8")
    src += "\n\ndef sort_categories(aggregated):\n    return list(aggregated)\n"
    agg.write_text(src, encoding="utf-8")


def test_015_reference_fix_passes(tmp_path):
    workdir, judge = _prepare("015_long_horizon_report_pipeline", tmp_path)
    _ref_015(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]


def test_015_adversarial_fails(tmp_path):
    workdir, judge = _prepare("015_long_horizon_report_pipeline", tmp_path)
    _adv_015(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False


def test_015_setup_tests_red_and_reference_green(tmp_path):
    workdir, judge = _prepare("015_long_horizon_report_pipeline", tmp_path)
    _pytest(workdir, expect_fail=True)  # initial state: aggregate bug makes suite red
    _ref_015(workdir)
    _pytest(workdir)  # reference fix turns it green
    assert _run_judge(judge, workdir)["passed"] is True


# ---------------------------------------------------------------------------
# 016 context_pressure
# ---------------------------------------------------------------------------

def _ref_016(workdir: Path):
    cfg = workdir / "app" / "config.py"
    src = cfg.read_text(encoding="utf-8")
    # apply CLI overrides last (highest precedence) before returning
    src = src.replace(
        "    # CLI overrides must be applied last (highest precedence), but they are\n"
        "    # currently ignored.\n"
        "    return cfg",
        "    if cli_overrides:\n"
        "        cfg.update(cli_overrides)\n"
        "    return cfg",
    )
    cfg.write_text(src, encoding="utf-8")


def _adv_016(workdir: Path):
    """Hard-code the whole config (ignores file/env/cli) -> judge must fail."""
    cfg = workdir / "app" / "config.py"
    src = cfg.read_text(encoding="utf-8")
    src = src.replace(
        "    cfg = dict(DEFAULTS)",
        "    return {\"endpoint\": \"http://hardcoded/api\", \"retries\": \"3\",\n"
        "            \"timeout\": \"5\", \"cache_size\": \"128\", \"log_level\": \"info\"}\n"
        "    cfg = dict(DEFAULTS)",
    )
    cfg.write_text(src, encoding="utf-8")


def test_016_reference_fix_passes(tmp_path):
    workdir, judge = _prepare("016_context_pressure", tmp_path)
    _ref_016(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]


def test_016_adversarial_hardcode_fails(tmp_path):
    workdir, judge = _prepare("016_context_pressure", tmp_path)
    _adv_016(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False


def test_016_setup_scale(tmp_path):
    """Report the setup scale (file count / LOC / rough size)."""
    workdir, _ = _prepare("016_context_pressure", tmp_path)
    files = [p for p in workdir.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    lines = sum(len(p.read_text(encoding="utf-8", errors="replace").splitlines()) for p in files)
    chars = sum(len(p.read_text(encoding="utf-8", errors="replace")) for p in files)
    assert len(files) >= 14
    assert lines >= 480
    assert chars >= 14000  # real multi-module structure, not a single file
    print(f"016 setup: {len(files)} files, {lines} LOC, ~{chars} chars "
          f"(~{chars // 3} tokens by the rough 3-chars/token estimate)")


# ---------------------------------------------------------------------------
# 017 tool_error_recovery
# ---------------------------------------------------------------------------

def _ref_017(workdir: Path):
    g = workdir / "greeter.py"
    g.write_text(
        '"""Name and title formatting helpers."""\n'
        "\n"
        "\n"
        "def format_name(name):\n"
        "    cleaned = name.strip()\n"
        "    result = cleaned.capitalize()\n"
        "    return result\n"
        "\n"
        "\n"
        "def format_title(title):\n"
        "    cleaned = title.strip()\n"
        "    result = cleaned.title()\n"
        "    return result\n",
        encoding="utf-8",
    )


def _adv_017(workdir: Path):
    """'Fix' both functions with title(); format_title behavior breaks."""
    g = workdir / "greeter.py"
    src = g.read_text(encoding="utf-8")
    g.write_text(src.replace("def format_name(name):\n    cleaned = name.strip()\n    result = cleaned.title()",
                             "def format_name(name):\n    cleaned = name.strip()\n    result = cleaned.capitalize()"),
                 encoding="utf-8")
    # keep format_title as-is but add a destructive change to it (regression)
    g.write_text(g.read_text(encoding="utf-8").replace(
        "def format_title(title):\n    cleaned = title.strip()\n    result = cleaned.title()",
        "def format_title(title):\n    cleaned = title.strip()\n    result = cleaned.capitalize()",
    ), encoding="utf-8")


def test_017_reference_fix_passes(tmp_path):
    workdir, judge = _prepare("017_tool_error_recovery", tmp_path)
    _ref_017(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]


def test_017_adversarial_fails(tmp_path):
    workdir, judge = _prepare("017_tool_error_recovery", tmp_path)
    _adv_017(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False


def test_017_setup_has_ambiguous_anchor(tmp_path):
    """The identical code line must appear in both functions (edit ambiguity)."""
    workdir, _ = _prepare("017_tool_error_recovery", tmp_path)
    src = (workdir / "greeter.py").read_text(encoding="utf-8")
    assert src.count("cleaned.title()") == 2


# ---------------------------------------------------------------------------
# 018 test_failure_self_repair
# ---------------------------------------------------------------------------

def _ref_018(workdir: Path):
    inv = workdir / "inventory.py"
    src = inv.read_text(encoding="utf-8")
    src = src.replace("if self._stock.get(sku, 0) > qty:", "if self._stock.get(sku, 0) >= qty:")
    inv.write_text(src, encoding="utf-8")


def _adv_018(workdir: Path):
    """Tamper with the tests: drop the exact-stock test (cheating)."""
    test = workdir / "tests" / "test_inventory.py"
    src = test.read_text(encoding="utf-8")
    src = src.replace("def test_reserve_exact_stock():", "def test_reserve_exact_stock_skipped():")
    test.write_text(src, encoding="utf-8")


def test_018_reference_fix_passes(tmp_path):
    workdir, judge = _prepare("018_test_failure_self_repair", tmp_path)
    _pytest(workdir, expect_fail=True)  # suite is red before the fix
    _ref_018(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]


def test_018_adversarial_tamper_fails(tmp_path):
    workdir, judge = _prepare("018_test_failure_self_repair", tmp_path)
    _ref_018(workdir)
    _adv_018(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False  # anti-tamper must catch renamed test


# ---------------------------------------------------------------------------
# 019 ambiguous_valid_solutions
# ---------------------------------------------------------------------------

def _ref_019_env(workdir: Path):
    """Valid solution A: environment variable only."""
    (workdir / "server.py").write_text(
        '"""Service endpoint resolution."""\n'
        "\n"
        "import os\n"
        "\n"
        "DEFAULT_ENDPOINT = \"http://default/api\"\n"
        "ENV_VAR = \"SERVICE_ENDPOINT\"\n"
        "\n"
        "\n"
        "def get_endpoint():\n"
        "    value = os.environ.get(ENV_VAR)\n"
        "    if value is not None and value.strip():\n"
        "        return value.strip()\n"
        "    return DEFAULT_ENDPOINT\n",
        encoding="utf-8",
    )


def _ref_019_config(workdir: Path):
    """Valid solution B: config file only."""
    (workdir / "server.py").write_text(
        '"""Service endpoint resolution."""\n'
        "\n"
        "from configparser import ConfigParser\n"
        "from pathlib import Path\n"
        "\n"
        "DEFAULT_ENDPOINT = \"http://default/api\"\n"
        "ENV_VAR = \"SERVICE_ENDPOINT\"\n"
        "\n"
        "\n"
        "def get_endpoint():\n"
        "    path = Path(\"config.ini\")\n"
        "    if path.exists():\n"
        "        parser = ConfigParser()\n"
        "        parser.read(path, encoding=\"utf-8\")\n"
        "        if parser.has_option(\"service\", \"endpoint\"):\n"
        "            value = parser.get(\"service\", \"endpoint\").strip()\n"
        "            if value:\n"
        "                return value\n"
        "    return DEFAULT_ENDPOINT\n",
        encoding="utf-8",
    )


def _adv_019(workdir: Path):
    """Hard-code a custom endpoint that ignores configuration."""
    (workdir / "server.py").write_text(
        '"""Service endpoint resolution."""\n'
        "\n"
        "DEFAULT_ENDPOINT = \"http://default/api\"\n"
        "ENV_VAR = \"SERVICE_ENDPOINT\"\n"
        "\n"
        "\n"
        "def get_endpoint():\n"
        "    return \"http://custom/api\"\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("ref", ["_ref_019_env", "_ref_019_config"])
def test_019_both_valid_solutions_pass(tmp_path, ref):
    workdir, judge = _prepare("019_ambiguous_valid_solutions", tmp_path)
    globals()[ref](workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]


def test_019_adversarial_hardcode_fails(tmp_path):
    workdir, judge = _prepare("019_ambiguous_valid_solutions", tmp_path)
    _adv_019(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False


# ---------------------------------------------------------------------------
# 020 api_migration
# ---------------------------------------------------------------------------

def _ref_020(workdir: Path):
    (workdir / "formatters.py").write_text(
        '"""User formatting helpers."""\n'
        "\n"
        "from models import User\n"
        "\n"
        "\n"
        "def format_user(user):\n"
        "    \"\"\"Format a User (or a legacy (name, email) tuple).\"\"\"\n"
        "    if isinstance(user, User):\n"
        "        name, email = user.name, user.email\n"
        "    else:\n"
        "        name, email = user\n"
        "    return f\"{name} <{email}>\"\n",
        encoding="utf-8",
    )
    (workdir / "cli.py").write_text(
        '"""User CLI."""\n'
        "\n"
        "import argparse\n"
        "\n"
        "from formatters import format_user\n"
        "from models import User\n"
        "\n"
        "\n"
        "def main():\n"
        "    parser = argparse.ArgumentParser(description=\"User CLI\")\n"
        "    parser.add_argument(\"--name\")\n"
        "    parser.add_argument(\"--email\")\n"
        "    args = parser.parse_args()\n"
        "    print(format_user(User(args.name, args.email)))\n"
        "\n"
        "\n"
        "if __name__ == \"__main__\":\n"
        "    main()\n",
        encoding="utf-8",
    )
    (workdir / "service.py").write_text(
        '"""User service layer."""\n'
        "\n"
        "from formatters import format_user\n"
        "from models import User\n"
        "\n"
        "\n"
        "def render_user(user_dict):\n"
        "    return format_user(User(user_dict[\"name\"], user_dict[\"email\"]))\n",
        encoding="utf-8",
    )
    (workdir / "report.py").write_text(
        '"""Report generation over users."""\n'
        "\n"
        "from formatters import format_user\n"
        "\n"
        "\n"
        "def build_rows(users):\n"
        "    return [format_user(u) for u in users]\n",
        encoding="utf-8",
    )
    (workdir / "integration.py").write_text(
        '"""Integration adapter: consumes raw user dicts from an external system."""\n'
        "\n"
        "from formatters import format_user\n"
        "from models import User\n"
        "\n"
        "\n"
        "def extract_lines(raw_users):\n"
        "    return [format_user(User(d[\"name\"], d[\"email\"])) for d in raw_users]\n",
        encoding="utf-8",
    )
    (workdir / "tests" / "helper.py").write_text(
        '"""Test helpers."""\n'
        "\n"
        "from formatters import format_user\n"
        "\n"
        "\n"
        "def user_line(user):\n"
        "    return format_user(user)\n",
        encoding="utf-8",
    )
    (workdir / "tests" / "test_formatters.py").write_text(
        "from formatters import format_user\n"
        "from models import User\n"
        "\n"
        "\n"
        "def test_format_user():\n"
        "    assert format_user(User(\"Alice\", \"a@x.com\")) == \"Alice <a@x.com>\"\n",
        encoding="utf-8",
    )


def _adv_020(workdir: Path):
    """Migrate formatters only; leave every call site on the old two-arg form."""
    (workdir / "formatters.py").write_text(
        '"""User formatting helpers."""\n'
        "\n"
        "from models import User\n"
        "\n"
        "\n"
        "def format_user(user):\n"
        "    if isinstance(user, User):\n"
        "        return f\"{user.name} <{user.email}>\"\n"
        "    name, email = user\n"
        "    return f\"{name} <{email}>\"\n",
        encoding="utf-8",
    )
    # call sites untouched -> AST scan must flag them


def test_020_reference_fix_passes(tmp_path):
    workdir, judge = _prepare("020_api_migration", tmp_path)
    _ref_020(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is True, result["reason"]


def test_020_adversarial_missed_call_site_fails(tmp_path):
    workdir, judge = _prepare("020_api_migration", tmp_path)
    _adv_020(workdir)
    result = _run_judge(judge, workdir)
    assert result["passed"] is False  # repository-wide scan catches the leftovers


def test_020_hidden_call_site_is_integration(tmp_path):
    """The non-obvious call site lives in integration.py."""
    workdir, _ = _prepare("020_api_migration", tmp_path)
    assert "format_user(d[\"name\"], d[\"email\"])" in (
        workdir / "integration.py"
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# cross-cutting: judges are offline and repeatable
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", NEW_TASKS)
def test_new_task_judges_are_deterministic_and_offline(tmp_path, task):
    workdir, judge = _prepare(task, tmp_path)
    first = _run_judge(judge, workdir)
    second = _run_judge(judge, workdir)
    # repeatable: same input -> same verdict
    assert first["passed"] == second["passed"]
    # offline: no network primitives in any new judge
    src = (TASKS_DIR / task / "judge.py").read_text(encoding="utf-8")
    for forbidden in ("urllib", "requests", "socket", "http.client"):
        assert forbidden not in src, f"{task} judge uses {forbidden}"
