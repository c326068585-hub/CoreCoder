"""M01 judge: single exact tool selection (support__get_refund_status)."""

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

TARGET = "support__get_refund_status"
EXPECTED_ARGS = {"order_id": "ORD-1042"}
ANSWER_MARKERS = ("REFUNDED",)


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
        reasons.append("final answer missing status marker")
    return structured_result(
        called_ok and args_ok and answer_ok,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
