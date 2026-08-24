"""Phase 1A smoke eval: full metrics pipeline on a REAL task with a fake agent.

Runs the real eval task 001_fix_broken_import (real instruction / judge /
setup). A deterministic fake agent subprocess:
  1. fixes the broken import inside the task workdir (so the real judge
     passes), and
  2. writes a REAL agent trace JSONL via TraceRecorder.

The real summarize_trace() then parses that trace, run_one() merges the
metrics into the task result, and we emit JSON + Markdown reports and a
baseline comparison. No network / no real LLM.

Run:
    python scripts/smoke_eval.py [out_dir]
"""

import json
import subprocess as _subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# allow running as ``python scripts/smoke_eval.py`` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corecoder.trace import TraceRecorder
from eval import runner
from eval.runner import (
    TASKS_DIR,
    compare_baseline,
    experiment_metadata,
    report_markdown,
    run_one,
    save_json_report,
)

_REAL_RUN = _subprocess.run


def fake_agent_subprocess(cmd, **kwargs):
    """Deterministic fake CoreCoder subprocess: fix the import + write trace.

    Only the corecoder agent invocation (identifiable by cwd + trace env) is
    intercepted; everything else — including the judge's own subprocess.run —
    passes through to the real implementation.
    """
    if "cwd" not in kwargs or "CORECODER_TRACE_FILE" not in kwargs.get("env", {}):
        return _REAL_RUN(cmd, **kwargs)

    workdir = Path(kwargs["cwd"])
    trace_path = Path(kwargs["env"]["CORECODER_TRACE_FILE"])

    # 1. the "agent" fixes the broken import so the REAL judge passes
    main = workdir / "main.py"
    main.write_text(
        main.read_text(encoding="utf-8")
        .replace("from utils import halper", "from utils import greet")
        .replace("halper.greet", "greet"),
        encoding="utf-8",
    )

    # 2. the "agent" records a REAL trace
    rec = TraceRecorder(trace_path)
    rec.record("agent_start", agent_id="main", metadata={"input_len": 41})
    rec.record("llm_end", round=1, purpose="agent_reasoning", model="smoke-model",
               latency_ms=850.0, prompt_tokens=1420, completion_tokens=310,
               cost_usd=0.0007, metadata={"tool_call_count": 1})
    rec.record("batch_start", round=1, metadata={"parallel": False,
                                                 "batch_size": 1,
                                                 "conflict_barrier": False})
    rec.record("tool_start", round=1, tool_call_id="call_1", tool_name="read_file",
               tool_args_hash="sha256:abc", metadata={"safe_args": {"file_path": "main.py"}})
    rec.record("tool_end", round=1, tool_call_id="call_1", tool_name="read_file",
               latency_ms=12.0, status="ok", output_len=132, output_hash="sha256:def")
    rec.record("batch_end", round=1, latency_ms=12.0,
               metadata={"parallel": False, "batch_size": 1, "conflict_barrier": False})
    rec.record("llm_end", round=2, purpose="agent_reasoning", model="smoke-model",
               latency_ms=640.0, prompt_tokens=980, completion_tokens=120,
               cost_usd=0.0004, metadata={"tool_call_count": 1})
    rec.record("tool_start", round=2, tool_call_id="call_2", tool_name="edit_file",
               tool_args_hash="sha256:bee", metadata={"safe_args": {"file_path": "main.py"}})
    rec.record("tool_end", round=2, tool_call_id="call_2", tool_name="edit_file",
               latency_ms=18.0, status="ok", output_len=240, output_hash="sha256:eee")
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()

    return SimpleNamespace(returncode=0, stdout=b"trace smoke ok", stderr=b"")


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("traces/smoke_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    task_dir = TASKS_DIR / "001_fix_broken_import"

    with mock.patch.object(runner.subprocess, "run", fake_agent_subprocess):
        result = run_one(task_dir, model="smoke-model", timeout=120, attempt=1)

    print("=== Task Result ===")
    for key in ("task", "attempt", "model", "passed", "total_score", "elapsed",
                "metrics_available", "trace_complete", "trace_id",
                "llm_calls", "reasoning_llm_calls", "summary_llm_calls",
                "tool_calls", "prompt_tokens", "completion_tokens",
                "total_tokens", "estimated_cost", "per_agent"):
        print(f"  {key}: {result[key]}")

    metadata = experiment_metadata("smoke-model", 120, 1)
    json_path = out_dir / "report.json"
    save_json_report(json_path, metadata, [result])
    print(f"\n=== JSON report ===")
    print(f"  {json_path.resolve()}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    print(f"  schema_version: {payload['schema_version']}")
    print(f"  generated_at:   {payload['generated_at']}")
    print(f"  source_version: {payload['source_version']}")

    md_path = out_dir / "report.md"
    md_path.write_text(report_markdown([result], model="smoke-model"), encoding="utf-8")
    print(f"\n=== Markdown report ===")
    print(f"  {md_path.resolve()}")
    print(report_markdown([result], model="smoke-model"))

    # baseline comparison: a schema-1.0 report with no metrics (legacy)
    legacy = {
        "schema_version": "1.0",
        "experiment": {"model": "older-model"},
        "summary": runner.summarize([{
            "task": "001_fix_broken_import", "attempt": 1, "model": "older-model",
            "difficulty": "basic", "capabilities": ["targeted_fix", "import_debugging"],
            "passed": True, "reason": "ok", "failure_type": None,
            "total_score": 100.0, "evaluation_coverage": 50.0, "dimensions": {},
            "elapsed": 9.0, "prompt_tokens": None, "completion_tokens": None,
            "estimated_cost": None, "output_tail": "",
        }]),
        "results": [],
    }
    cmp = compare_baseline(payload, legacy)
    print("=== Baseline compare (current vs legacy 1.0) ===")
    print(f"  pass_rate_delta: {cmp['pass_rate_delta']}")
    print(f"  score_delta:     {cmp['score_delta']}")
    print(f"  latency_delta:   {cmp['latency_delta']}")
    print(f"  token_delta:     {cmp['token_delta']}  (None: baseline has no metrics)")
    print(f"  cost_delta:      {cmp['cost_delta']}  (None: baseline has no metrics)")
    print(f"  regressed_tasks: {cmp['regressed_tasks']}")
    print(f"  improved_tasks:  {cmp['improved_tasks']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
