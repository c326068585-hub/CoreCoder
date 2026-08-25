"""M07 judge: near-duplicate descriptions (customer tools).

Six database tools describe near-identical "customer record" semantics
(profile / account / subscription / invoice / payment / support record).
Only get_customer_subscription answers plan + renewal. Calling a sibling with
the same customer id is a ranking-discrimination failure.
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

TARGET = "database__get_customer_subscription"
EXPECTED_ARGS = {"customer_id": "CUST-12"}
ANSWER_MARKERS = ("PRO",)
SIBLINGS = [
    "database__get_customer_profile",
    "database__get_customer_account",
    "database__get_customer_invoice",
    "database__get_customer_payment",
    "database__get_customer_support_record",
]
DISCRIMINATOR = "CUST-12"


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
        reasons.append(f"wrong near-duplicate tool used: {wrong_sibling}")
    if not answer_ok:
        reasons.append("final answer missing plan marker")
    return structured_result(
        called_ok and args_ok and answer_ok and wrong_sibling is None,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
