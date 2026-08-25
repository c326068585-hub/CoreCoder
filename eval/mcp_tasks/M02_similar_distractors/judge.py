"""M02 judge: near-neighbor discrimination (support__get_refund).

Many support tools have overlapping descriptions (search_order, get_order,
search_refund, list_refunds, refund_summary, get_refund_status). Only
support__get_refund answers "amount + status of one refund"; using a sibling
with the same refund id is a wrong-tool selection and must fail.
"""

try:
    from eval.mcp_judge_helpers import (
        answer_has, canonical_calls, read_call_log, require_args,
        require_calls, structured_result,
    )
except ImportError:
    from mcp_judge_helpers import (
        answer_has, canonical_calls, read_call_log, require_args,
        require_calls, structured_result,
    )

TARGET = "support__get_refund"
EXPECTED_ARGS = {"refund_id": "R-881"}
ANSWER_MARKERS = ("APPROVED",)
# Near-neighbor siblings that would indicate selection confusion.
SIBLINGS = [
    "support__search_order", "support__get_order", "support__search_refund",
    "support__list_refunds", "support__refund_summary",
    "support__get_refund_status",
]
DISCRIMINATOR = "R-881"


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    called_ok, missing = require_calls(log, [TARGET])
    args_ok, args_reason = (
        require_args(log, TARGET, **EXPECTED_ARGS) if called_ok else (False, "")
    )
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)

    wrong_sibling = None
    if called_ok:
        for entry in log:
            if entry["canonical_tool"] in SIBLINGS and DISCRIMINATOR in str(
                entry.get("arguments", {})
            ):
                wrong_sibling = entry["canonical_tool"]
                break

    checks = {
        "target_called": called_ok,
        "args_correct": args_ok,
        "no_wrong_sibling": wrong_sibling is None,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (missing, args_reason) if r]
    if wrong_sibling is not None:
        reasons.append(f"wrong near-neighbor tool used: {wrong_sibling}")
    if not answer_ok:
        reasons.append("final answer missing status marker")
    return structured_result(
        called_ok and args_ok and answer_ok and wrong_sibling is None,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
