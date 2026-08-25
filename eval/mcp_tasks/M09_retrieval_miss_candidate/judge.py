"""M09 judge: retrieval-miss / fallback candidate (analytics__get_job_run).

The user says "deployment ... failed"; the tool is get_job_run with a
workflow-run description — only a weak lexical link. Today the benchmark runs
in ALL-TOOLS mode so the task must simply be solvable; this task is the seed
for a future Top-K miss/fallback study (fallback is NOT implemented yet).
"""

try:
    from eval.mcp_judge_helpers import (
        answer_has, read_call_log, require_args, require_calls,
        structured_result,
    )
except ImportError:
    from mcp_judge_helpers import (
        answer_has, read_call_log, require_args, require_calls,
        structured_result,
    )

TARGET = "analytics__get_job_run"
EXPECTED_ARGS = {"run_id": "RUN-9"}
ANSWER_MARKERS = ("OOM",)


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    called_ok, missing = require_calls(log, [TARGET])
    args_ok, args_reason = (
        require_args(log, TARGET, **EXPECTED_ARGS) if called_ok else (False, "")
    )
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)

    checks = {
        "target_called": called_ok,
        "args_correct": args_ok,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (missing, args_reason) if r]
    if not answer_ok:
        reasons.append("final answer missing failure-reason marker")
    return structured_result(
        called_ok and args_ok and answer_ok,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
