"""eval/runner.py — Run evaluation tasks against CoreCoder."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root so subprocess inherits API keys
load_dotenv(
    Path(__file__).resolve().parent.parent / ".env"
)

TASKS_DIR = Path(__file__).parent / "tasks"


def load_judge(judge_path: Path):
    spec = importlib.util.spec_from_file_location("judge", judge_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.judge


def run_one(task_dir: Path, model: str = "deepseek-chat", timeout: int = 300) -> dict:
    name = task_dir.name
    instruction = (task_dir / "instruction.txt").read_text(encoding="utf-8").strip()
    judge = load_judge(task_dir / "judge.py")

    workdir = Path(tempfile.mkdtemp(prefix=f"eval_{name}_"))
    shutil.copytree(task_dir / "setup", workdir, dirs_exist_ok=True)

    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "corecoder", "-m", model, "-p", instruction],
            capture_output=True, timeout=timeout, cwd=str(workdir),
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        )
        elapsed = time.time() - start
        stdout = (result.stdout or b"").decode("utf-8", errors="replace")
        stderr = (result.stderr or b"").decode("utf-8", errors="replace")
        output_tail = stdout[-3000:] + "\n--- stderr ---\n" + stderr[-2000:]
        output_tail = output_tail.strip()
    except subprocess.TimeoutExpired:
        shutil.rmtree(workdir, ignore_errors=True)
        return {"task": name, "passed": False, "reason": f"Timeout ({timeout}s)", "elapsed": timeout}

    try:
        passed, reason = judge(str(workdir))
    except Exception as e:
        passed, reason = False, f"Judge error: {e}"

    shutil.rmtree(workdir, ignore_errors=True)
    return {"task": name, "passed": passed, "reason": reason, "elapsed": round(elapsed, 1), "output_tail": output_tail[-600:]}


def run_all(model: str = "deepseek-chat", timeout: int = 300, tasks: list[str] | None = None):
    task_dirs = sorted(TASKS_DIR.iterdir())
    if tasks:
        task_dirs = [d for d in task_dirs if d.name in tasks]

    results = []
    for i, d in enumerate(task_dirs, 1):
        if not d.is_dir() or not (d / "instruction.txt").exists():
            continue
        print(f"[{i}/{len(task_dirs)}] {d.name} ... ", end="", flush=True)
        r = run_one(d, model=model, timeout=timeout)
        status = "PASS" if r["passed"] else "FAIL"
        print(f"{status} ({r['elapsed']}s) — {r['reason'][:100]}")
        results.append(r)

    return results


def report(results: list[dict]) -> str:
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    lines = [
        "=" * 60,
        f"Results: {passed}/{total} passed ({passed/total*100:.0f}%)" if total else "No tasks run",
        "=" * 60,
    ]
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        lines.append(f"  {mark} {r['task']} ({r['elapsed']}s)")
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
    p.add_argument("--timeout", type=int, default=300, help="Timeout per task in seconds")
    args = p.parse_args()

    results = run_all(model=args.model, timeout=args.timeout, tasks=args.task)
    print()
    print(report(results))
