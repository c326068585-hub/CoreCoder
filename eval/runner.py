"""eval/runner.py — Run evaluation tasks against CoreCoder.

Metrics pipeline (Phase 1A):

    Task Setup -> CoreCoder subprocess -> Agent Trace JSONL
        -> summarize_trace() -> Task Result (with telemetry)
        -> aggregate -> JSON / Markdown report -> baseline compare

Semantics:

- Every ``task x attempt`` gets its own trace file, injected via the
  ``CORECODER_TRACE_FILE`` env var. ``CORECODER_TRACE_CONTENT`` is never set
  (privacy-first default).
- Traces live OUTSIDE the task workdir, so a judge scanning the workspace can
  never mistake telemetry for user changes.
- "Task passed" and "trace complete" are independent dimensions. A missing or
  incomplete trace never fails a task, and never fakes metrics as 0: when no
  data was collected, process metrics are None.
"""

import importlib.util
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from .scoring import DIMENSION_WEIGHTS, failed_score, normalize_judge_result
except ImportError:  # ``python eval/runner.py``
    from scoring import DIMENSION_WEIGHTS, failed_score, normalize_judge_result

try:
    from corecoder.trace import summarize_trace
except ImportError:  # ``python eval/runner.py`` without installed package
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from corecoder.trace import summarize_trace

# Load .env from project root so subprocess inherits API keys
load_dotenv(
    Path(__file__).resolve().parent.parent / ".env"
)

TASKS_DIR = Path(__file__).parent / "tasks"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_SCHEMA_VERSION = "2.0"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def percentile(values: list[float], percent: float) -> float | None:
    """Linear-interpolated percentile, or None for an empty sample."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 3)


def source_version() -> str:
    """Return a Git commit when available, otherwise a deterministic source hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return f"git:{result.stdout.strip()}"
    except (OSError, subprocess.SubprocessError):
        pass

    digest = hashlib.sha256()
    for path in sorted((PROJECT_ROOT / "corecoder").rglob("*.py")):
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
        digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def experiment_metadata(model: str, timeout: int, repeats: int) -> dict:
    thinking_mode = os.getenv("CORECODER_THINKING_MODE") or "provider_default"
    effort = os.getenv("CORECODER_REASONING_EFFORT") or "provider_default"
    temperature = float(os.getenv("CORECODER_TEMPERATURE", "0"))
    # DeepSeek thinking mode ignores sampling parameters (temperature/top_p/
    # penalties) even when sent: they are recorded as requested but not
    # effective. Other providers are not assumed to follow this rule.
    temperature_effective = not (
        model.startswith("deepseek-") and thinking_mode == "enabled"
    )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "provider": os.getenv("CORECODER_PROVIDER", "openai"),
        "temperature": temperature,
        "temperature_requested": temperature,
        "temperature_effective": temperature_effective,
        "thinking_mode": thinking_mode,
        "reasoning_effort": effort,
        "max_tokens": int(os.getenv("CORECODER_MAX_TOKENS", "4096")),
        "max_rounds": 50,  # Agent default; not configurable via env
        "timeout_seconds": timeout,
        "repeats": repeats,
        "commit_sha": source_version(),
        "source_version": source_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def load_judge(judge_path: Path):
    spec = importlib.util.spec_from_file_location("judge", judge_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.judge


def load_task_metadata(task_dir: Path) -> dict:
    path = task_dir / "metadata.json"
    if not path.exists():
        return {"difficulty": "unclassified", "capabilities": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    capabilities = data.get("capabilities", [])
    if not isinstance(capabilities, list) or not all(
        isinstance(item, str) for item in capabilities
    ):
        raise ValueError(f"{path}: capabilities must be a list of strings")
    return {
        **data,
        "difficulty": str(data.get("difficulty", "unclassified")),
        "capabilities": capabilities,
    }


# ---------------------------------------------------------------------------
# trace -> result metrics
# ---------------------------------------------------------------------------

def _no_trace_metrics() -> dict:
    """Result-level metrics when no trace data could be collected.

    Everything is None: "not collected" must never be read as "zero calls".
    """
    return {
        "metrics_available": False,
        "trace_complete": False,
        "trace_id": None,
        "trace_schema_version": None,
        "llm_calls": None,
        "reasoning_llm_calls": None,
        "summary_llm_calls": None,
        "tool_calls": None,
        "tool_calls_by_name": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "prompt_cache_hit_tokens": None,
        "prompt_cache_miss_tokens": None,
        "cache_hit_rate": None,
        "estimated_cost": None,
        "cost_estimation_mode": "unavailable",
        "llm_latency_ms": None,
        "tool_latency_ms": None,
        "retry_count": None,
        "compression_count": None,
        "compression_by_layer": None,
        "approval_count": None,
        "parallel_batches": None,
        "serial_batches": None,
        "read_file_calls": None,
        "unique_files_read": None,
        "repeat_file_reads": None,
        "repeat_read_ratio": None,
        "memory_enabled": False,
        "memory_update_count": 0,
        "memory_extract_failures": 0,
        "memory_peak_estimated_tokens": None,
        "tool_disclosure_mode": "all",
        "mcp_registry_tool_count": None,
        "mcp_top_k": None,
        "mcp_working_set_max": None,
        "mcp_fast_path_all": None,
        "mcp_initial_selected_count": None,
        "tool_search_calls": 0,
        "tool_search_results_total": 0,
        "tool_search_misses": 0,
        "mcp_tools_activated": 0,
        "mcp_initial_retrieval_count": 0,
        "legacy_total_search_operations": 0,
        "mcp_working_set_peak": None,
        "mcp_active_tool_count_peak": None,
        "errors": {"count": 0, "by_category": {}, "first": []},
        "per_agent": None,
        "malformed_lines": None,
    }


def _read_trace_metrics(trace_path: Path) -> dict:
    """Summarize one agent trace into result-level metrics.

    Never raises: a missing / malformed / unreadable trace yields
    ``metrics_available=False`` with None metrics.
    """
    try:
        s = summarize_trace(trace_path)
    except Exception:
        return _no_trace_metrics()
    return {
        "metrics_available": s["metrics_available"],
        "trace_complete": s["trace_complete"],
        "trace_id": s["trace_id"],
        "trace_schema_version": s["schema_version"],
        "llm_calls": s["llm_calls"],
        "reasoning_llm_calls": s["reasoning_llm_calls"],
        "summary_llm_calls": s["summary_llm_calls"],
        "tool_calls": s["tool_calls"],
        "tool_calls_by_name": s["tool_calls_by_name"],
        "prompt_tokens": s["prompt_tokens"],
        "completion_tokens": s["completion_tokens"],
        "total_tokens": s["total_tokens"],
        "prompt_cache_hit_tokens": s["prompt_cache_hit_tokens"],
        "prompt_cache_miss_tokens": s["prompt_cache_miss_tokens"],
        "cache_hit_rate": s["cache_hit_rate"],
        "estimated_cost": s["estimated_cost"],
        "cost_estimation_mode": s["cost_estimation_mode"],
        "llm_latency_ms": s["llm_latency_ms"],
        "tool_latency_ms": s["tool_latency_ms"],
        "retry_count": s["retry_count"],
        "compression_count": s["compression_count"],
        "compression_by_layer": s["compression_by_layer"],
        "approval_count": s["approval_count"],
        "parallel_batches": s["parallel_batches"],
        "serial_batches": s["serial_batches"],
        "errors": s["errors"],
        "per_agent": s["per_agent"],
        "read_file_calls": s["read_file_calls"],
        "unique_files_read": s["unique_files_read"],
        "repeat_file_reads": s["repeat_file_reads"],
        "repeat_read_ratio": s["repeat_read_ratio"],
        "memory_enabled": s["memory_enabled"],
        "memory_update_count": s["memory_update_count"],
        "memory_extract_failures": s["memory_extract_failures"],
        "memory_peak_estimated_tokens": s["memory_peak_estimated_tokens"],
        "tool_disclosure_mode": s["tool_disclosure_mode"],
        "mcp_registry_tool_count": s["mcp_registry_tool_count"],
        "mcp_top_k": s["mcp_top_k"],
        "mcp_working_set_max": s["mcp_working_set_max"],
        "mcp_fast_path_all": s["mcp_fast_path_all"],
        "mcp_initial_selected_count": s["mcp_initial_selected_count"],
        "tool_search_calls": s["tool_search_calls"],
        "tool_search_results_total": s["tool_search_results_total"],
        "tool_search_misses": s["tool_search_misses"],
        "mcp_tools_activated": s["mcp_tools_activated"],
        "mcp_initial_retrieval_count": s["mcp_initial_retrieval_count"],
        "legacy_total_search_operations": s["legacy_total_search_operations"],
        "mcp_working_set_peak": s["mcp_working_set_peak"],
        "mcp_active_tool_count_peak": s["mcp_active_tool_count_peak"],
        "malformed_lines": s["malformed_lines"],
    }


def run_one(
    task_dir: Path,
    model: str = "deepseek-chat",
    timeout: int = 300,
    attempt: int = 1,
) -> dict:
    name = task_dir.name
    metadata = load_task_metadata(task_dir)
    effective_timeout = min(timeout, int(metadata.get("timeout_seconds", timeout)))
    instruction = (task_dir / "instruction.txt").read_text(encoding="utf-8").strip()
    judge = load_judge(task_dir / "judge.py")

    # Isolated task workspace AND an isolated trace location outside of it:
    # telemetry can never be seen by a judge that scans the workdir.
    workdir = Path(tempfile.mkdtemp(prefix=f"eval_{name}_"))
    trace_dir = Path(tempfile.mkdtemp(prefix=f"eval_trace_{name}_"))
    trace_path = trace_dir / "trace.jsonl"
    shutil.copytree(task_dir / "setup", workdir, dirs_exist_ok=True)

    def cleanup() -> None:
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(trace_dir, ignore_errors=True)

    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "corecoder", "-m", model, "-p", instruction],
            capture_output=True, timeout=effective_timeout, cwd=str(workdir),
            env={
                **os.environ,
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUTF8": "1",
                "CORECODER_TRACE_FILE": str(trace_path),
                # CORECODER_TRACE_CONTENT is intentionally NOT set here:
                # eval traces stay privacy-first by default.
            },
        )
        elapsed = time.time() - start
        stdout = (result.stdout or b"").decode("utf-8", errors="replace")
        stderr = (result.stderr or b"").decode("utf-8", errors="replace")
        output_tail = stdout[-3000:] + "\n--- stderr ---\n" + stderr[-2000:]
        output_tail = output_tail.strip()
        score = None
    except subprocess.TimeoutExpired:
        elapsed = effective_timeout
        output_tail = ""
        score = failed_score(f"Timeout ({effective_timeout}s)", "timeout")

    trace_metrics = _read_trace_metrics(trace_path)

    if score is not None:  # timeout path
        cleanup()
        return {
            "run_id": uuid.uuid4().hex,
            "task": name, "attempt": attempt, "model": model,
            "difficulty": metadata["difficulty"],
            "capabilities": metadata["capabilities"],
            **score, "elapsed": elapsed,
            **trace_metrics, "output_tail": "",
        }

    try:
        score = normalize_judge_result(judge(str(workdir)))
    except Exception as e:
        score = failed_score(f"Judge error: {e}", "judge_error")

    cleanup()
    return {
        "run_id": uuid.uuid4().hex,
        "task": name, "attempt": attempt, "model": model,
        "difficulty": metadata["difficulty"],
        "capabilities": metadata["capabilities"],
        **score, "elapsed": round(elapsed, 1),
        **trace_metrics, "output_tail": output_tail[-600:],
    }


def run_all(
    model: str = "deepseek-chat",
    timeout: int = 300,
    tasks: list[str] | None = None,
    repeats: int = 1,
):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    task_dirs = sorted(TASKS_DIR.iterdir())
    if tasks:
        task_dirs = [d for d in task_dirs if d.name in tasks]

    task_dirs = [
        d for d in task_dirs
        if d.is_dir() and (d / "instruction.txt").exists()
    ]
    total_runs = len(task_dirs) * repeats
    results = []
    current = 0
    for d in task_dirs:
        for attempt in range(1, repeats + 1):
            current += 1
            print(
                f"[{current}/{total_runs}] {d.name} attempt {attempt}/{repeats} ... ",
                end="", flush=True,
            )
            r = run_one(d, model=model, timeout=timeout, attempt=attempt)
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"{status} ({r['elapsed']}s, score {r['total_score']:.1f}, "
                f"coverage {r['evaluation_coverage']:.0f}%) - {r['reason'][:100]}"
            )
            results.append(r)

    return results


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _average(items: list[dict], key: str) -> float | None:
    """Average a metric over attempts where it is actually available.

    Only attempts with ``metrics_available=True`` and a non-None value
    participate; None values are never treated as 0.
    """
    values = [
        float(item[key]) for item in items
        if item.get("metrics_available") and item.get(key) is not None
    ]
    return round(sum(values) / len(values), 4) if values else None


def _sum_available(items: list[dict], key: str) -> float | int | None:
    values = [
        float(item[key]) for item in items
        if item.get("metrics_available") and item.get(key) is not None
    ]
    return round(sum(values), 6) if values else None


def summarize(results: list[dict]) -> dict:
    """Aggregate results, keeping the legacy fields and adding telemetry.

    ``trace_coverage`` and ``complete_trace_rate`` are computed over ALL
    attempts (their denominators are the attempt counts, per spec).
    """
    grouped = defaultdict(list)
    by_difficulty = defaultdict(list)
    by_capability = defaultdict(list)
    for result in results:
        grouped[result["task"]].append(result)
        by_difficulty[result.get("difficulty", "unclassified")].append(result)
        for capability in result.get("capabilities", []):
            by_capability[capability].append(result)

    def metrics(items: list[dict]) -> dict:
        elapsed = [float(item["elapsed"]) for item in items]
        failures = Counter(
            item.get("failure_type") or "unspecified"
            for item in items if not item["passed"]
        )
        available = sum(1 for item in items if item.get("metrics_available"))
        complete = sum(1 for item in items if item.get("trace_complete"))
        tokens = [
            float(item["total_tokens"]) for item in items
            if item.get("metrics_available") and item.get("total_tokens") is not None
        ]
        hit_tokens = sum(
            float(item["prompt_cache_hit_tokens"]) for item in items
            if item.get("metrics_available") and item.get("prompt_cache_hit_tokens") is not None
        )
        miss_tokens = sum(
            float(item["prompt_cache_miss_tokens"]) for item in items
            if item.get("metrics_available") and item.get("prompt_cache_miss_tokens") is not None
        )
        cost_known_attempts = sum(
            1 for item in items
            if item.get("metrics_available")
            and item.get("estimated_cost") is not None
        )
        cache_total = hit_tokens + miss_tokens
        return {
            "attempts": len(items),
            "passed": sum(item["passed"] for item in items),
            "success_rate": round(
                sum(item["passed"] for item in items) / len(items) * 100, 2
            ) if items else 0.0,
            "average_score": round(
                sum(item["total_score"] for item in items) / len(items), 2
            ) if items else 0.0,
            "elapsed_p50": percentile(elapsed, 50),
            "elapsed_p95": percentile(elapsed, 95),
            "failure_types": dict(sorted(failures.items())),
            # telemetry aggregation
            "trace_coverage": round(available / len(items) * 100, 2) if items else 0.0,
            "complete_trace_rate": round(complete / len(items) * 100, 2) if items else 0.0,
            "avg_elapsed": round(sum(elapsed) / len(elapsed), 1) if elapsed else None,
            "median_elapsed": percentile(elapsed, 50),
            "avg_total_tokens": _average(items, "total_tokens"),
            "median_total_tokens": percentile(tokens, 50),
            "avg_estimated_cost": _average(items, "estimated_cost"),
            "total_estimated_cost": _sum_available(items, "estimated_cost"),
            "cache_hit_rate": (
                round(hit_tokens / cache_total, 4) if cache_total > 0 else None
            ),
            "cost_coverage": round(cost_known_attempts / available, 4) if available else None,
            "avg_llm_calls": _average(items, "llm_calls"),
            "avg_reasoning_llm_calls": _average(items, "reasoning_llm_calls"),
            "avg_summary_llm_calls": _average(items, "summary_llm_calls"),
            "avg_tool_calls": _average(items, "tool_calls"),
            "avg_retry_count": _average(items, "retry_count"),
            "avg_compression_count": _average(items, "compression_count"),
            "avg_read_file_calls": _average(items, "read_file_calls"),
            "avg_repeat_read_ratio": _average(items, "repeat_read_ratio"),
            "parallel_batch_total": _sum_available(items, "parallel_batches"),
            "serial_batch_total": _sum_available(items, "serial_batches"),
        }

    return {
        "overall": metrics(results),
        "tasks": {name: metrics(items) for name, items in sorted(grouped.items())},
        "difficulty": {
            name: metrics(items) for name, items in sorted(by_difficulty.items())
        },
        "capabilities": {
            name: metrics(items) for name, items in sorted(by_capability.items())
        },
    }


def summarize_by_task(results: list[dict]) -> dict:
    """Per-task repeat statistics (the basis for trustworthy benchmarks).

    ``success_rate`` is over ALL attempts of the task; metric averages skip
    attempts without usable trace data.
    """
    grouped = defaultdict(list)
    for result in results:
        grouped[result["task"]].append(result)

    out = {}
    for name, items in sorted(grouped.items()):
        passed = sum(item["passed"] for item in items)
        elapsed = [float(item["elapsed"]) for item in items]
        out[name] = {
            "attempts": len(items),
            "success_rate": round(passed / len(items), 4) if items else 0.0,
            "average_score": round(
                sum(item["total_score"] for item in items) / len(items), 2
            ) if items else None,
            "average_elapsed": round(sum(elapsed) / len(elapsed), 1) if elapsed else None,
            "average_tokens": _average(items, "total_tokens"),
            "average_cost": _average(items, "estimated_cost"),
            "average_llm_calls": _average(items, "llm_calls"),
            "average_tool_calls": _average(items, "tool_calls"),
        }
    return out


def _trace_health(results: list[dict]) -> dict:
    available = sum(1 for r in results if r.get("metrics_available"))
    complete = sum(1 for r in results if r.get("trace_complete"))
    incomplete = sum(
        1 for r in results
        if r.get("metrics_available") and not r.get("trace_complete")
    )
    missing = sum(1 for r in results if not r.get("metrics_available"))
    pass_with_incomplete = [
        (r["task"], r.get("attempt")) for r in results
        if r.get("passed") and r.get("metrics_available") and not r.get("trace_complete")
    ]
    return {
        "attempts": len(results),
        "metrics_available": available,
        "complete": complete,
        "incomplete": incomplete,
        "missing": missing,
        "pass_with_incomplete": pass_with_incomplete,
    }


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------

def save_json_report(path: Path, metadata: dict, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_version": metadata.get("source_version"),
        "experiment_metadata": metadata,
        "model": metadata.get("model"),
        "summary": summarize(results),
        "results": results,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _fmt(value, suffix: str = "", ndigits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{ndigits}f}{suffix}"
    return f"{value}{suffix}"


def report_markdown(results: list[dict], model: str | None = None) -> str:
    """Markdown report. Pure function, no Rich dependency."""
    if not results:
        return "# CoreCoder Eval Report\n\nNo results.\n"
    model = model or results[0].get("model", "?")
    s = summarize(results)
    overall = s["overall"]
    by_task = summarize_by_task(results)
    health = _trace_health(results)

    lines = ["# CoreCoder Eval Report", ""]
    lines.append("## Overview")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---:|---:|")
    overview_rows = [
        ("Model", model),
        ("Tasks", len(by_task)),
        ("Attempts", overall["attempts"]),
        ("Pass Rate", _fmt(overall["success_rate"], "%")),
        ("Average Score", _fmt(overall["average_score"], "/100")),
        ("Trace Coverage", _fmt(overall["trace_coverage"], "%")),
        ("Complete Trace Rate", _fmt(overall["complete_trace_rate"], "%")),
        ("Average Latency (s)", _fmt(overall["avg_elapsed"], "", 1)),
        ("Average Tokens", _fmt(overall["avg_total_tokens"])),
        ("Total Cost (USD)", _fmt(overall["total_estimated_cost"], "", 6)),
        ("Cost Coverage", _fmt(overall["cost_coverage"])),
        ("Average LLM Calls", _fmt(overall["avg_llm_calls"])),
        ("Average Tool Calls", _fmt(overall["avg_tool_calls"])),
    ]
    for label, value in overview_rows:
        lines.append(f"| {label} | {value} |")

    lines += ["", "## Per Task", "", "| Task | Attempts | Success Rate | Score | "
              "Latency (s) | Tokens | Cost | LLM Calls | Tool Calls | Trace |"]
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for task, t in by_task.items():
        trace_label = _task_trace_label(results, task)
        lines.append(
            f"| {task} | {t['attempts']} | {_fmt(t['success_rate'] * 100, '%')} "
            f"| {_fmt(t['average_score'], '/100')} | {_fmt(t['average_elapsed'], '', 1)} "
            f"| {_fmt(t['average_tokens'])} | {_fmt(t['average_cost'], '', 6)} "
            f"| {_fmt(t['average_llm_calls'])} | {_fmt(t['average_tool_calls'])} "
            f"| {trace_label} |"
        )

    lines += ["", "## By Difficulty", "", "| Difficulty | Attempts | Pass Rate | Score | "
              "Latency (s) | Tokens | Cost | Tool Calls |"]
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in s["difficulty"].items():
        lines.append(
            f"| {name} | {m['attempts']} | {_fmt(m['success_rate'], '%')} "
            f"| {_fmt(m['average_score'])} | {_fmt(m['avg_elapsed'], '', 1)} "
            f"| {_fmt(m['avg_total_tokens'])} | {_fmt(m['avg_estimated_cost'], '', 6)} "
            f"| {_fmt(m['avg_tool_calls'])} |"
        )

    lines += ["", "## By Capability", "", "| Capability | Attempts | Pass Rate | Score | "
              "Latency (s) | Tokens | Cost | Tool Calls |"]
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in s["capabilities"].items():
        lines.append(
            f"| {name} | {m['attempts']} | {_fmt(m['success_rate'], '%')} "
            f"| {_fmt(m['average_score'])} | {_fmt(m['avg_elapsed'], '', 1)} "
            f"| {_fmt(m['avg_total_tokens'])} | {_fmt(m['avg_estimated_cost'], '', 6)} "
            f"| {_fmt(m['avg_tool_calls'])} |"
        )

    lines += ["", "## Trace Health", "",
              "| Status | Attempts |", "|---|---:|",
              f"| Metrics Available | {health['metrics_available']} |",
              f"| Complete | {health['complete']} |",
              f"| Incomplete (agent started, no end) | {health['incomplete']} |",
              f"| Missing (no trace data) | {health['missing']} |"]
    if health["pass_with_incomplete"]:
        lines.append("")
        lines.append("**Note:** task passed but trace incomplete: "
                     + ", ".join(f"{t} (attempt {a})" for t, a in health["pass_with_incomplete"]))

    lines.append("")
    return "\n".join(lines)


def _task_trace_label(results: list[dict], task: str) -> str:
    items = [r for r in results if r["task"] == task]
    if any(r.get("metrics_available") and not r.get("trace_complete") for r in items):
        n = sum(1 for r in items if r.get("metrics_available") and not r.get("trace_complete"))
        return f"incomplete({n})"
    if any(not r.get("metrics_available") for r in items):
        return "missing"
    return "complete"


def report(results: list[dict]) -> str:
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    lines = [
        "=" * 60,
        f"Results: {passed}/{total} passed ({passed/total*100:.0f}%)" if total else "No tasks run",
        "=" * 60,
    ]
    if total:
        summary = summarize(results)["overall"]
        average_score = sum(r["total_score"] for r in results) / total
        average_coverage = sum(r["evaluation_coverage"] for r in results) / total
        lines.append(f"Average score: {average_score:.1f}/100")
        lines.append(f"Average scoring coverage: {average_coverage:.1f}%")
        lines.append(
            f"Elapsed: P50 {summary['elapsed_p50']}s, "
            f"P95 {summary['elapsed_p95']}s"
        )
        lines.append(
            f"Trace: coverage {summary['trace_coverage']:.1f}%, "
            f"complete {summary['complete_trace_rate']:.1f}%"
        )
        if summary["failure_types"]:
            failures = ", ".join(
                f"{name}={count}"
                for name, count in summary["failure_types"].items()
            )
            lines.append(f"Failure types: {failures}")
        full_summary = summarize(results)
        if full_summary["difficulty"]:
            lines.append("Difficulty:")
            for name, metrics in full_summary["difficulty"].items():
                lines.append(
                    f"  {name}: {metrics['success_rate']:.1f}% success, "
                    f"score {metrics['average_score']:.1f}, "
                    f"P50 {metrics['elapsed_p50']}s"
                )
        if full_summary["capabilities"]:
            lines.append("Capabilities:")
            for name, metrics in full_summary["capabilities"].items():
                lines.append(
                    f"  {name}: {metrics['success_rate']:.1f}% success, "
                    f"score {metrics['average_score']:.1f}"
                )
        lines.append("Dimensions:")
        for name in DIMENSION_WEIGHTS:
            values = []
            for result in results:
                dimension = result["dimensions"][name]
                if dimension["evaluated"]:
                    values.append(
                        dimension["score"] / dimension["max_score"] * 100
                    )
            if values:
                lines.append(
                    f"  {name}: {sum(values) / len(values):.1f}/100 "
                    f"({len(values)}/{total} tasks evaluated)"
                )
            else:
                lines.append(f"  {name}: not evaluated")
        lines.append("-" * 60)
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        trace_mark = " [TRACE INCOMPLETE]" if (
            r.get("metrics_available") and not r.get("trace_complete")
        ) else (" [NO TRACE]" if not r.get("metrics_available") else "")
        lines.append(
            f"  {mark}{trace_mark} {r['task']} attempt {r.get('attempt', 1)} "
            f"({r['elapsed']}s, "
            f"score {r['total_score']:.1f}, "
            f"coverage {r['evaluation_coverage']:.0f}%)"
        )
        lines.append(f"    {r['reason']}")
        if not r["passed"] and r.get("output_tail"):
            lines.append("    --- output tail ---")
            for line in r["output_tail"].split("\n")[-8:]:
                safe = line.encode("ascii", errors="replace").decode("ascii")[:150]
                lines.append(f"    | {safe}")
    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# baseline comparison
# ---------------------------------------------------------------------------

def _load_report(report) -> dict:
    """Accept a report dict or a JSON file path; tolerate both schema 1.0
    ("experiment") and 2.0 ("experiment_metadata") payload keys."""
    if isinstance(report, (str, Path)):
        with open(report, encoding="utf-8") as fh:
            report = json.load(fh)
    if not isinstance(report, dict):
        raise TypeError("report must be a dict or a JSON file path")
    return report


def compare_baseline(current_report, baseline_report) -> dict:
    """Compare two eval reports (dict or JSON path). No Git coupling.

    ``regressed_tasks``: baseline success_rate > current success_rate
    (baseline PASS -> current FAIL lands here).
    Metric deltas are None when either side lacks the metric; missing metrics
    are never treated as 0.
    """
    current = _load_report(current_report)
    baseline = _load_report(baseline_report)

    def overall(report: dict) -> dict:
        return report.get("summary", {}).get("overall", {})

    def num(value) -> float | None:
        if value is None:
            return None
        return float(value)

    cur, base = overall(current), overall(baseline)
    cur_rate = num(cur.get("success_rate")) or 0.0
    base_rate = num(base.get("success_rate")) or 0.0

    def delta(cur_key: str, base_key: str) -> float | None:
        cur_val = num(cur.get(cur_key))
        base_val = num(base.get(base_key))
        if cur_val is None or base_val is None:
            return None
        return round(cur_val - base_val, 4)

    base_tasks = baseline.get("summary", {}).get("tasks", {})
    cur_tasks = current.get("summary", {}).get("tasks", {})

    def task_rate(tasks: dict, name: str) -> float:
        return float(tasks.get(name, {}).get("success_rate", 0.0))

    regressed = sorted(
        name for name in base_tasks
        if task_rate(base_tasks, name) > task_rate(cur_tasks, name)
    )
    improved = sorted(
        name for name in base_tasks
        if task_rate(base_tasks, name) < task_rate(cur_tasks, name)
    )

    return {
        "pass_rate_delta": round(cur_rate - base_rate, 2),
        "score_delta": delta("average_score", "average_score"),
        "latency_delta": delta("avg_elapsed", "avg_elapsed"),
        "token_delta": delta("avg_total_tokens", "avg_total_tokens"),
        "cost_delta": delta("avg_estimated_cost", "avg_estimated_cost"),
        "improved_tasks": improved,
        "regressed_tasks": regressed,
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run CoreCoder eval suite")
    p.add_argument("-m", "--model", default="deepseek-chat", help="Model name")
    p.add_argument("-t", "--task", action="append", help="Run a specific task (repeatable)")
    p.add_argument(
        "--timeout", type=int, default=300,
        help="Maximum timeout per task in seconds",
    )
    p.add_argument("--repeats", type=int, default=1, help="Attempts per task")
    p.add_argument("--json-output", type=Path, help="Write reproducible JSON results")
    p.add_argument("--markdown-output", type=Path, help="Write a Markdown report")
    args = p.parse_args()

    metadata = experiment_metadata(args.model, args.timeout, args.repeats)
    results = run_all(
        model=args.model,
        timeout=args.timeout,
        tasks=args.task,
        repeats=args.repeats,
    )
    print()
    print(report(results))
    if args.json_output:
        save_json_report(args.json_output, metadata, results)
        print(f"JSON results: {args.json_output.resolve()}")
    if args.markdown_output:
        args.markdown_output.write_text(
            report_markdown(results, model=args.model), encoding="utf-8"
        )
        print(f"Markdown report: {args.markdown_output.resolve()}")
