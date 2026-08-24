"""eval/runner.py — Run evaluation tasks against CoreCoder."""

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

from dotenv import load_dotenv

try:
    from .scoring import DIMENSION_WEIGHTS, failed_score, normalize_judge_result
except ImportError:  # ``python eval/runner.py``
    from scoring import DIMENSION_WEIGHTS, failed_score, normalize_judge_result

# Load .env from project root so subprocess inherits API keys
load_dotenv(
    Path(__file__).resolve().parent.parent / ".env"
)

TASKS_DIR = Path(__file__).parent / "tasks"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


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
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "provider": os.getenv("CORECODER_PROVIDER", "openai"),
        "temperature": float(os.getenv("CORECODER_TEMPERATURE", "0")),
        "max_tokens": int(os.getenv("CORECODER_MAX_TOKENS", "4096")),
        "timeout_seconds": timeout,
        "repeats": repeats,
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

    workdir = Path(tempfile.mkdtemp(prefix=f"eval_{name}_"))
    shutil.copytree(task_dir / "setup", workdir, dirs_exist_ok=True)

    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "corecoder", "-m", model, "-p", instruction],
            capture_output=True, timeout=effective_timeout, cwd=str(workdir),
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        )
        elapsed = time.time() - start
        stdout = (result.stdout or b"").decode("utf-8", errors="replace")
        stderr = (result.stderr or b"").decode("utf-8", errors="replace")
        output_tail = stdout[-3000:] + "\n--- stderr ---\n" + stderr[-2000:]
        output_tail = output_tail.strip()
    except subprocess.TimeoutExpired:
        shutil.rmtree(workdir, ignore_errors=True)
        score = failed_score(f"Timeout ({effective_timeout}s)", "timeout")
        return {
            "run_id": uuid.uuid4().hex,
            "task": name, "attempt": attempt, "model": model,
            "difficulty": metadata["difficulty"],
            "capabilities": metadata["capabilities"],
            **score, "elapsed": effective_timeout,
            "prompt_tokens": None, "completion_tokens": None,
            "estimated_cost": None, "output_tail": "",
        }

    try:
        score = normalize_judge_result(judge(str(workdir)))
    except Exception as e:
        score = failed_score(f"Judge error: {e}", "judge_error")

    shutil.rmtree(workdir, ignore_errors=True)
    return {
        "run_id": uuid.uuid4().hex,
        "task": name, "attempt": attempt, "model": model,
        "difficulty": metadata["difficulty"],
        "capabilities": metadata["capabilities"],
        **score, "elapsed": round(elapsed, 1),
        "prompt_tokens": None, "completion_tokens": None,
        "estimated_cost": None, "output_tail": output_tail[-600:],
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


def summarize(results: list[dict]) -> dict:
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


def save_json_report(path: Path, metadata: dict, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "experiment": metadata,
        "summary": summarize(results),
        "results": results,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
        lines.append(
            f"  {mark} {r['task']} attempt {r.get('attempt', 1)} "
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
