"""MCP eval runner: run M01-M10 tasks against the real agent with isolated,
temporary MCP servers.

Mirrors ``eval/runner.py``'s result schema and report pipeline and reuses its
helpers (judge loading, trace metrics, scoring, reports). Each attempt gets:

- an independent workspace (task ``setup/`` copied in),
- an independent trace directory,
- an independent temporary HOME containing a generated ``.corecoder/mcp.json``
  that points at deterministic stdio fixture servers (one per namespace),
- an independent call log the task judge reads.

The user's real ``~/.corecoder/mcp.json`` is never read, written, or touched:
the agent subprocess runs with ``HOME``/``USERPROFILE`` overridden to the
temporary home. Servers exit on stdin EOF (parent agent closed the pipe, e.g.
on kill or timeout) and confirm via a ``server_exit`` marker line.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

try:
    from eval.runner import (
        _read_trace_metrics, failed_score, load_judge, load_task_metadata,
        normalize_judge_result, report_markdown, save_json_report,
        source_version, summarize, summarize_by_task,
    )
    from eval.mcp_catalog import (
        catalog_server_count, catalog_tool_count, generate_tool_catalog,
    )
except ImportError:  # ``python eval/mcp_runner.py``
    from runner import (
        _read_trace_metrics, failed_score, load_judge, load_task_metadata,
        normalize_judge_result, report_markdown, save_json_report,
        source_version, summarize, summarize_by_task,
    )
    from mcp_catalog import (
        catalog_server_count, catalog_tool_count, generate_tool_catalog,
    )

MCP_TASKS_DIR = Path(__file__).resolve().parent / "mcp_tasks"
FIXTURE_SERVER = Path(__file__).resolve().parent / "mcp_fixture_server.py"

# How long to wait for every spawned fixture server to confirm exit.
SERVER_EXIT_WAIT_SECONDS = 5.0


# ---------------------------------------------------------------------------
# isolation helpers
# ---------------------------------------------------------------------------

def _write_mcp_config(
    temp_home: Path,
    catalog: dict,
    catalog_path: Path,
    data_path: Path | None,
    call_log_path: Path,
    server_timeout: float = 15.0,
) -> Path:
    """Write an isolated ``.corecoder/mcp.json`` inside ``temp_home``.

    One stdio server per catalog namespace; every server writes to the same
    shared call log. Returns the config path.
    """
    cfg_dir = temp_home / ".corecoder"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    servers = {}
    for server in catalog:
        args = [
            str(FIXTURE_SERVER),
            "--server", server,
            "--catalog", str(catalog_path),
            "--call-log", str(call_log_path),
        ]
        if data_path is not None:
            args += ["--data", str(data_path)]
        servers[server] = {
            "command": sys.executable,
            "args": args,
            "timeout": server_timeout,
        }
    config_path = cfg_dir / "mcp.json"
    config_path.write_text(
        json.dumps({"mcpServers": servers}), encoding="utf-8"
    )
    return config_path


def _agent_env(temp_home: Path, trace_path: Path) -> dict:
    """Environment for the agent subprocess: isolated HOME/USERPROFILE so the
    user's real MCP config and sessions are never touched."""
    env = {
        **os.environ,
        "HOME": str(temp_home),
        "USERPROFILE": str(temp_home),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CORECODER_TRACE_FILE": str(trace_path),
    }
    return env


def _server_markers(log_path: Path) -> tuple[set[str], set[str]]:
    """(started servers, exited servers) seen in the call log so far."""
    started: set[str] = set()
    exited: set[str] = set()
    try:
        with open(log_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = entry.get("event")
                server = entry.get("server")
                if not server:
                    continue
                if event == "server_start":
                    started.add(server)
                elif event == "server_exit":
                    exited.add(server)
    except OSError:
        pass
    return started, exited


def _wait_for_server_exit(log_path: Path, timeout: float = SERVER_EXIT_WAIT_SECONDS) -> bool:
    """Wait until every started fixture server has confirmed exit."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        started, exited = _server_markers(log_path)
        if started and started == exited:
            return True
        if not started:
            return True  # nothing spawned (should not happen in practice)
        time.sleep(0.05)
    print(
        f"[MCP eval] warning: servers did not confirm exit within {timeout}s",
        file=sys.stderr,
    )
    return False


# ---------------------------------------------------------------------------
# single attempt
# ---------------------------------------------------------------------------

def run_mcp_one(
    task_dir: Path,
    model: str = "deepseek-chat",
    timeout: int = 300,
    attempt: int = 1,
) -> dict:
    """Run one MCP eval task attempt with full per-attempt isolation."""
    name = task_dir.name
    metadata = load_task_metadata(task_dir)
    effective_timeout = min(timeout, int(metadata.get("timeout_seconds", timeout)))
    instruction = (task_dir / "instruction.txt").read_text(encoding="utf-8").strip()
    judge = load_judge(task_dir / "judge.py")

    scale = int(metadata.get("mcp_tool_count", 10))
    seed = int(metadata.get("catalog_seed", 0))
    required = list(metadata.get("target_tools", []) or [])
    catalog = generate_tool_catalog(scale, seed, required=required)
    actual_scale = catalog_tool_count(catalog)
    if actual_scale != scale:
        raise ValueError(
            f"{name}: catalog has {actual_scale} tools, expected {scale}"
        )

    workdir = Path(tempfile.mkdtemp(prefix=f"mcp_eval_{name}_"))
    trace_dir = Path(tempfile.mkdtemp(prefix=f"mcp_trace_{name}_"))
    temp_home = Path(tempfile.mkdtemp(prefix=f"mcp_home_{name}_"))
    trace_path = trace_dir / "trace.jsonl"
    call_log_path = trace_dir / "calls.jsonl"
    catalog_path = trace_dir / "catalog.json"
    data_src = task_dir / "data_fixture.json"
    data_path = trace_dir / "data_fixture.json" if data_src.exists() else None

    try:
        catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
        if data_path is not None:
            shutil.copyfile(data_src, data_path)
        _write_mcp_config(temp_home, catalog, catalog_path, data_path, call_log_path)
        if (task_dir / "setup").exists():
            shutil.copytree(task_dir / "setup", workdir, dirs_exist_ok=True)

        start = time.time()
        stdout_tail = ""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "corecoder", "-m", model, "-p", instruction],
                capture_output=True, timeout=effective_timeout, cwd=str(workdir),
                env=_agent_env(temp_home, trace_path),
            )
            elapsed = time.time() - start
            stdout = (result.stdout or b"").decode("utf-8", errors="replace")
            stderr = (result.stderr or b"").decode("utf-8", errors="replace")
            stdout_tail = stdout[-3000:] + "\n--- stderr ---\n" + stderr[-2000:]
            stdout_tail = stdout_tail.strip()
            score = None
        except subprocess.TimeoutExpired:
            elapsed = effective_timeout
            score = failed_score(f"Timeout ({effective_timeout}s)", "timeout")

        _wait_for_server_exit(call_log_path)
        trace_metrics = _read_trace_metrics(trace_path)

        if score is None:
            try:
                score = normalize_judge_result(
                    judge(
                        str(workdir),
                        str(call_log_path),
                        stdout_tail,
                        trace_metrics,
                    )
                )
            except Exception as e:
                score = failed_score(f"Judge error: {e}", "judge_error")

        return {
            "run_id": uuid.uuid4().hex,
            "task": name,
            "attempt": attempt,
            "model": model,
            "difficulty": metadata["difficulty"],
            "capabilities": metadata["capabilities"],
            "mcp_tool_count": actual_scale,
            "server_count": catalog_server_count(catalog),
            **score,
            "elapsed": round(elapsed, 1),
            **trace_metrics,
            "output_tail": stdout_tail[-600:],
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(trace_dir, ignore_errors=True)
        shutil.rmtree(temp_home, ignore_errors=True)


# ---------------------------------------------------------------------------
# batch / reports / manifest
# ---------------------------------------------------------------------------

def run_mcp_all(
    model: str = "deepseek-chat",
    timeout: int = 300,
    tasks: list[str] | None = None,
    repeats: int = 1,
):
    """Run all M01-M10 tasks (repeat-major), mirroring runner.run_all."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    task_dirs = sorted(MCP_TASKS_DIR.iterdir())
    if tasks:
        task_dirs = [d for d in task_dirs if d.name in tasks]
    task_dirs = [
        d for d in task_dirs
        if d.is_dir() and (d / "instruction.txt").exists()
    ]
    total = len(task_dirs) * repeats
    results = []
    current = 0
    for d in task_dirs:
        for attempt in range(1, repeats + 1):
            current += 1
            print(f"[{current}/{total}] {d.name} attempt {attempt}/{repeats} ... ",
                  end="", flush=True)
            r = run_mcp_one(d, model=model, timeout=timeout, attempt=attempt)
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"{status} ({r['elapsed']}s, score {r['total_score']:.1f}, "
                f"scale {r['mcp_tool_count']}) - {r['reason'][:100]}"
            )
            results.append(r)
    return results


def manifest() -> list[dict]:
    """M01-M10 benchmark manifest (developer-facing only; target_tools here
    are never injected into any agent prompt)."""
    rows = []
    for d in sorted(MCP_TASKS_DIR.iterdir()):
        if not d.is_dir() or not (d / "metadata.json").exists():
            continue
        m = load_task_metadata(d)
        rows.append({
            "task": d.name,
            "mcp_tool_count": m.get("mcp_tool_count"),
            "catalog_seed": m.get("catalog_seed"),
            "target_tools": m.get("target_tools", []),
            "required_tool_count": m.get("required_tool_count"),
            "distractor_count": m.get("distractor_count"),
            "difficulty": m["difficulty"],
            "capabilities": m["capabilities"],
        })
    return rows


def schema_scaling() -> list[dict]:
    """Local deterministic schema-cost scaling (0/10/30/50/80 MCP tools).

    Uses the real context estimator and the real system prompt: reports
    ``tool_schema_tokens`` (LLM tools parameter), ``system_inventory_tokens``
    (name+description inventory in the system prompt) and the combined static
    tool overhead. No model is ever accessed.
    """
    from corecoder.context import estimate_context_tokens
    from corecoder.prompt import system_prompt
    from corecoder.tools import ALL_TOOLS

    builtin_schemas = [t.schema() for t in ALL_TOOLS]
    rows = []
    for mcp_count in (0, 10, 30, 50, 80):
        if mcp_count == 0:
            mcp_schemas = []
            mcp_inventory = []
        else:
            catalog = generate_tool_catalog(mcp_count, seed=1)
            mcp_schemas = []
            mcp_inventory = []
            for server, tools in catalog.items():
                for t in tools:
                    canonical = f"{server}__{t['name']}"
                    mcp_schemas.append({
                        "type": "function",
                        "function": {
                            "name": canonical,
                            "description": t["description"],
                            "parameters": t["inputSchema"],
                        },
                    })
                    mcp_inventory.append(
                        type("Inv", (), {"name": canonical,
                                         "description": t["description"]})()
                    )
        schemas = builtin_schemas + mcp_schemas
        inventory = list(ALL_TOOLS) + mcp_inventory
        prompt = system_prompt(inventory, cwd=".")
        est = estimate_context_tokens([], system_prompt=prompt, tools=schemas)
        rows.append({
            "mcp_tool_count": mcp_count,
            "tool_count": len(schemas),
            "tool_schema_tokens": est["tool_schema_tokens"],
            "system_inventory_tokens": est["system_tokens"],
            "combined_static_tool_tokens": est["estimated_context_tokens"],
        })
    return rows
