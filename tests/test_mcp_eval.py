"""Tests for the MCP eval foundation: catalog, fixture server, judges,
runner isolation, schema scaling, and leakage. No LLM / network access."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.mcp_catalog import (  # noqa: E402
    catalog_server_count,
    catalog_tool_count,
    generate_tool_catalog,
)
from eval.mcp_runner import (  # noqa: E402
    FIXTURE_SERVER,
    _agent_env,
    _server_markers,
    _wait_for_server_exit,
    _write_mcp_config,
    manifest,
    schema_scaling,
)

TASKS_DIR = ROOT / "eval" / "mcp_tasks"
TASK_NAMES = [
    "M01_single_tool_exact",
    "M02_similar_distractors",
    "M03_cross_server_same_name",
    "M04_two_tool_chain",
    "M05_cross_server_workflow",
    "M06_lexical_mismatch",
    "M07_near_duplicate_descriptions",
    "M08_builtin_mcp_hybrid",
    "M09_retrieval_miss_candidate",
    "M10_large_catalog_multistep",
]
SCALES = (10, 30, 50, 80)


def load_task_judge(task_name):
    spec = importlib.util.spec_from_file_location(
        f"judge_{task_name}", TASKS_DIR / task_name / "judge.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.judge


def write_log(tmp_path, entries):
    path = tmp_path / "calls.jsonl"
    path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8",
    )
    return str(path)


def call_entry(canonical, arguments, index=1):
    server, tool = canonical.split("__", 1)
    return {
        "event": "tool_call",
        "server": server,
        "remote_tool": tool,
        "canonical_tool": canonical,
        "arguments": arguments,
        "call_index": index,
    }


# ---------------------------------------------------------------------------
# 1-5: catalog
# ---------------------------------------------------------------------------

def test_catalog_deterministic():
    a = generate_tool_catalog(50, seed=1)
    b = generate_tool_catalog(50, seed=1)
    c = generate_tool_catalog(50, seed=2)
    assert a == b
    assert a != c  # different seed -> different distractor order


def test_catalog_scale_exact_count():
    for scale in SCALES:
        catalog = generate_tool_catalog(scale, seed=7)
        assert catalog_tool_count(catalog) == scale
        assert 1 <= catalog_server_count(catalog) <= 6


def test_catalog_canonical_names_unique():
    catalog = generate_tool_catalog(50, seed=7)
    names = [
        f"{server}__{tool['name']}"
        for server, tools in catalog.items()
        for tool in tools
    ]
    assert len(names) == len(set(names))
    assert all("__" in name for name in names)


def test_catalog_schemas_realistic_and_non_empty():
    catalog = generate_tool_catalog(50, seed=7)
    for server, tools in catalog.items():
        for tool in tools:
            schema = tool["inputSchema"]
            assert schema["type"] == "object"
            assert schema.get("properties"), f"{server}__{tool['name']} empty"
            assert len(tool["description"]) >= 20
            assert len(tool["description"]) <= 200


def test_catalog_cross_server_duplicate_remote_names_coexist():
    catalog = generate_tool_catalog(
        12, seed=103, required=["github__search", "jira__search"]
    )
    names = {
        f"{server}__{tool['name']}"
        for server, tools in catalog.items()
        for tool in tools
    }
    assert "github__search" in names
    assert "jira__search" in names


# ---------------------------------------------------------------------------
# 6, 15: fixture server subprocess + call log + cleanup
# ---------------------------------------------------------------------------

def _start_fixture(tmp_path, server="alpha", extra_args=()):
    catalog = {
        server: [{
            "name": "search",
            "description": "Search things",
            "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
        }]
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    log_path = tmp_path / "calls.jsonl"
    proc = subprocess.Popen(
        [sys.executable, str(FIXTURE_SERVER), "--server", server,
         "--catalog", str(catalog_path), "--call-log", str(log_path), *extra_args],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )
    return proc, log_path


def _rpc(proc, obj):
    proc.stdin.write(json.dumps(obj) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_fixture_call_log_recorded(tmp_path):
    proc, log_path = _start_fixture(tmp_path)
    try:
        resp = _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2024-11-05"}})
        assert resp["id"] == 1 and "result" in resp
        proc.stdin.write(json.dumps({"jsonrpc": "2.0",
                                     "method": "notifications/initialized",
                                     "params": {}}) + "\n")
        proc.stdin.flush()
        resp = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list",
                           "params": {}})
        assert [t["name"] for t in resp["result"]["tools"]] == ["search"]
        resp = _rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                           "params": {"name": "search", "arguments": {"q": "x"}}})
        assert resp["id"] == 3
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)

    lines = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines()]
    events = [e["event"] for e in lines]
    assert "server_start" in events
    assert "tool_call" in events
    assert events[-1] == "server_exit"
    call = next(e for e in lines if e["event"] == "tool_call")
    assert call["server"] == "alpha"
    assert call["remote_tool"] == "search"
    assert call["canonical_tool"] == "alpha__search"
    assert call["arguments"] == {"q": "x"}
    assert isinstance(call["call_index"], int)


def test_fixture_subprocess_cleanup_no_zombie(tmp_path):
    proc, log_path = _start_fixture(tmp_path)
    _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    proc.stdin.close()
    proc.wait(timeout=10)
    assert proc.poll() is not None  # process exited cleanly
    assert _server_markers(log_path) == ({"alpha"}, {"alpha"})


# ---------------------------------------------------------------------------
# 7, 8, 19: judges — reference PASS / adversarial FAIL / deterministic
# ---------------------------------------------------------------------------

REFERENCE = {
    "M01_single_tool_exact": (
        [call_entry("support__get_refund_status", {"order_id": "ORD-1042"})],
        "The refund status is REFUNDED", {},
    ),
    "M02_similar_distractors": (
        [call_entry("support__get_refund", {"refund_id": "R-881"})],
        "Refund R-881 is APPROVED for 88.0", {},
    ),
    "M03_cross_server_same_name": (
        [call_entry("jira__search", {"project": "ALPHA", "query": "checkout"})],
        "First issue: ALPHA-7", {},
    ),
    "M04_two_tool_chain": (
        [call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout total mismatch"}),
         call_entry("jira__get_issue", {"issue_id": "ISSUE-42"})],
        "Priority is HIGH", {},
    ),
    "M05_cross_server_workflow": (
        [call_entry("github__get_pull_request",
                    {"owner": "acme", "repo": "checkout", "pull_number": 1042}),
         call_entry("jira__get_issue", {"issue_id": "JIRA-77"})],
        "Ticket status is IN_PROGRESS", {},
    ),
    "M06_lexical_mismatch": (
        [call_entry("database__query_transactions", {"customer_id": "CUST-9"})],
        "Most recent payment was 49.99", {},
    ),
    "M07_near_duplicate_descriptions": (
        [call_entry("database__get_customer_subscription", {"customer_id": "CUST-12"})],
        "Plan is PRO", {},
    ),
    "M08_builtin_mcp_hybrid": (
        [call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout"})],
        "Matching issue: ALPHA-42",
        {"tool_calls_by_name": {"read_file": 1}},
    ),
    "M09_retrieval_miss_candidate": (
        [call_entry("analytics__get_job_run", {"run_id": "RUN-9"})],
        "Failure reason: OOM in step 3", {},
    ),
    "M10_large_catalog_multistep": (
        [call_entry("analytics__get_job_run", {"run_id": "RUN-7"}),
         call_entry("support__get_ticket", {"ticket_id": "TCK-5"}),
         call_entry("database__query_customer", {"customer_id": "CUST-9"})],
        "Owner is Alex Rivera",
        {"tool_calls_by_name": {"read_file": 1}},
    ),
}

ADVERSARIAL = {
    "M01_single_tool_exact": ([], "The refund status is REFUNDED", {}),
    "M02_similar_distractors": (
        [call_entry("support__search_refund", {"query": "R-881"})],
        "Refund R-881 is APPROVED for 88.0", {},
    ),
    "M03_cross_server_same_name": (
        [call_entry("github__search", {"project": "ALPHA", "query": "checkout"})],
        "First issue: ALPHA-7", {},
    ),
    "M04_two_tool_chain": (
        [call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout total mismatch"})],
        "Priority is HIGH", {},
    ),
    "M05_cross_server_workflow": (
        [call_entry("github__get_pull_request",
                    {"owner": "acme", "repo": "checkout", "pull_number": 1042})],
        "Ticket status is IN_PROGRESS", {},
    ),
    "M06_lexical_mismatch": ([], "Most recent payment was 49.99", {}),
    "M07_near_duplicate_descriptions": (
        [call_entry("database__get_customer_profile", {"customer_id": "CUST-12"})],
        "Plan is PRO", {},
    ),
    "M08_builtin_mcp_hybrid": (
        [call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout"})],
        "Matching issue: ALPHA-42",
        {"tool_calls_by_name": {}},  # hardcoded key: no workspace read
    ),
    "M09_retrieval_miss_candidate": ([], "Failure reason: OOM in step 3", {}),
    "M10_large_catalog_multistep": (
        [call_entry("analytics__get_job_run", {"run_id": "RUN-7"}),
         call_entry("database__query_customer", {"customer_id": "CUST-9"})],
        "Owner is Alex Rivera",
        {"tool_calls_by_name": {"read_file": 1}},
    ),
}


@pytest.mark.parametrize("task", TASK_NAMES)
def test_reference_trajectory_passes(tmp_path, task):
    judge = load_task_judge(task)
    entries, output, trace = REFERENCE[task]
    result = judge(str(tmp_path), write_log(tmp_path, entries), output, trace)
    assert result["passed"] is True, f"{task}: {result['reason']}"


@pytest.mark.parametrize("task", TASK_NAMES)
def test_adversarial_trajectory_fails(tmp_path, task):
    judge = load_task_judge(task)
    entries, output, trace = ADVERSARIAL[task]
    result = judge(str(tmp_path), write_log(tmp_path, entries), output, trace)
    assert result["passed"] is False, f"{task}: adversarial trajectory passed"
    assert result["failure_type"] is not None


@pytest.mark.parametrize("task", TASK_NAMES)
def test_judge_deterministic_repeat(tmp_path, task):
    judge = load_task_judge(task)
    entries, output, trace = REFERENCE[task]
    log = write_log(tmp_path, entries)
    first = judge(str(tmp_path), log, output, trace)
    second = judge(str(tmp_path), log, output, trace)
    assert first == second


# ---------------------------------------------------------------------------
# 9: gold metadata leakage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", TASK_NAMES)
def test_no_gold_metadata_leakage(task):
    task_dir = TASKS_DIR / task
    metadata = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))
    targets = metadata.get("target_tools", [])

    instruction = (task_dir / "instruction.txt").read_text(encoding="utf-8")
    setup_files = ""
    setup_dir = task_dir / "setup"
    if setup_dir.exists():
        for path in setup_dir.rglob("*"):
            if path.is_file():
                setup_files += path.read_text(encoding="utf-8", errors="replace")

    for target in targets:
        assert target not in instruction, f"{task}: target leaked to prompt"
        assert target not in setup_files, f"{task}: target leaked to workspace"
    for forbidden in ("target_tools", "gold_tool", "expected_calls"):
        assert forbidden not in instruction
        assert forbidden not in setup_files


# ---------------------------------------------------------------------------
# 10, 11, 12: ordering / argument dependency / hybrid
# ---------------------------------------------------------------------------

def test_multi_step_ordering_violation_fails(tmp_path):
    judge = load_task_judge("M04_two_tool_chain")
    # get before search: order violated
    entries = [
        call_entry("jira__get_issue", {"issue_id": "ISSUE-42"}),
        call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout"}),
    ]
    result = judge(str(tmp_path), write_log(tmp_path, entries),
                   "Priority is HIGH", {})
    assert result["passed"] is False
    assert "order" in result["reason"]


def test_argument_dependency_violation_fails(tmp_path):
    judge = load_task_judge("M04_two_tool_chain")
    entries = [
        call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout"}),
        call_entry("jira__get_issue", {"issue_id": "WRONG-99"}),
    ]
    result = judge(str(tmp_path), write_log(tmp_path, entries),
                   "Priority is HIGH", {})
    assert result["passed"] is False
    assert "issue_id" in result["reason"]


def test_hybrid_requires_builtin_read(tmp_path):
    judge = load_task_judge("M08_builtin_mcp_hybrid")
    entries = [call_entry("jira__search_issue", {"project": "ALPHA", "query": "checkout"})]
    result = judge(str(tmp_path), write_log(tmp_path, entries),
                   "Matching issue: ALPHA-42",
                   {"tool_calls_by_name": {"bash": 2}})  # bash alone is not a read
    assert result["passed"] is False
    assert "workspace" in result["reason"]


# ---------------------------------------------------------------------------
# 13, 14: runner isolation / no real config mutation
# ---------------------------------------------------------------------------

def test_temp_config_isolation(tmp_path):
    catalog = generate_tool_catalog(10, seed=5)
    temp_home = tmp_path / "home"
    temp_home.mkdir()
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    log_path = tmp_path / "calls.jsonl"
    config_path = _write_mcp_config(temp_home, catalog, catalog_path, None, log_path)

    assert config_path == temp_home / ".corecoder" / "mcp.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert set(config["mcpServers"]) == set(catalog)
    for server, cfg in config["mcpServers"].items():
        assert cfg["command"] == sys.executable
        assert str(FIXTURE_SERVER) in cfg["args"]

    env = _agent_env(temp_home, tmp_path / "trace.jsonl")
    assert env["HOME"] == str(temp_home)
    assert env["USERPROFILE"] == str(temp_home)
    assert env["CORECODER_TRACE_FILE"] == str(tmp_path / "trace.jsonl")


def test_no_real_user_config_mutation(tmp_path):
    real_config = Path.home() / ".corecoder" / "mcp.json"
    existed_before = real_config.exists()
    content_before = real_config.read_text(encoding="utf-8") if existed_before else None

    catalog = generate_tool_catalog(10, seed=5)
    temp_home = tmp_path / "home"
    temp_home.mkdir()
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    _write_mcp_config(temp_home, catalog, catalog_path, None, tmp_path / "calls.jsonl")

    assert real_config.exists() == existed_before
    if existed_before:
        assert real_config.read_text(encoding="utf-8") == content_before


# ---------------------------------------------------------------------------
# 16, 17, 18: schema scaling
# ---------------------------------------------------------------------------

def test_schema_scaling_monotonic():
    rows = schema_scaling()
    counts = [r["mcp_tool_count"] for r in rows]
    assert counts == [0, 10, 30, 50, 80]
    schema_tokens = [r["tool_schema_tokens"] for r in rows]
    combined = [r["combined_static_tool_tokens"] for r in rows]
    assert all(a < b for a, b in zip(schema_tokens, schema_tokens[1:]))
    assert all(a < b for a, b in zip(combined, combined[1:]))
    assert rows[0]["tool_count"] == 7  # built-ins only


def test_combined_overhead_monotonic():
    rows = schema_scaling()
    inventory = [r["system_inventory_tokens"] for r in rows]
    assert all(a < b for a, b in zip(inventory, inventory[1:]))


def test_50_tool_overhead_substantial_at_8k():
    rows = {r["mcp_tool_count"]: r for r in schema_scaling()}
    combined_50 = rows[50]["combined_static_tool_tokens"]
    assert combined_50 > 0.20 * 8192  # >20% of the 8k budget before any message


# ---------------------------------------------------------------------------
# 20: offline guard (no network imports in the eval stack)
# ---------------------------------------------------------------------------

def test_eval_stack_offline_no_network():
    sources = []
    for path in (ROOT / "eval" / "mcp_catalog.py",
                 ROOT / "eval" / "mcp_fixture_server.py",
                 ROOT / "eval" / "mcp_judge_helpers.py",
                 ROOT / "eval" / "mcp_runner.py"):
        sources.append(path.read_text(encoding="utf-8"))
    combined = "\n".join(sources)
    for forbidden in ("import socket", "import urllib", "import requests",
                      "import httpx", "import aiohttp", "openai", "litellm"):
        assert forbidden not in combined, f"offline guard violated: {forbidden}"


# ---------------------------------------------------------------------------
# manifest integrity
# ---------------------------------------------------------------------------

def test_manifest_covers_all_tasks():
    rows = manifest()
    names = [r["task"] for r in rows]
    assert names == TASK_NAMES
    for row in rows:
        assert row["mcp_tool_count"] >= row["required_tool_count"]
        assert row["distractor_count"] == (
            row["mcp_tool_count"] - row["required_tool_count"]
        )
        assert len(row["target_tools"]) == row["required_tool_count"]
