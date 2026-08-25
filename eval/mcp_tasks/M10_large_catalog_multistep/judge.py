"""M10 judge: large-catalog multi-step workflow (scale 50).

Three MCP tools across three servers with data dependencies, plus a workspace
read. Skipping any step (e.g. the incident lookup) must fail.
"""

try:
    from eval.mcp_judge_helpers import (
        answer_has, builtin_read_used, read_call_log, require_args,
        require_calls, structured_result,
    )
except ImportError:
    from mcp_judge_helpers import (
        answer_has, builtin_read_used, read_call_log, require_args,
        require_calls, structured_result,
    )

CHAIN = [
    "analytics__get_job_run",
    "support__get_ticket",
    "database__query_customer",
]
EXPECTED_RUN = {"run_id": "RUN-7"}
EXPECTED_TICKET = {"ticket_id": "TCK-5"}
EXPECTED_CUSTOMER = {"customer_id": "CUST-9"}
ANSWER_MARKERS = ("Alex Rivera",)


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    order_ok, order_reason = require_calls(log, CHAIN)
    run_ok, run_reason = (
        require_args(log, "analytics__get_job_run", **EXPECTED_RUN)
        if order_ok else (False, "")
    )
    ticket_ok, ticket_reason = (
        require_args(log, "support__get_ticket", **EXPECTED_TICKET)
        if order_ok else (False, "")
    )
    customer_ok, customer_reason = (
        require_args(log, "database__query_customer", **EXPECTED_CUSTOMER)
        if order_ok else (False, "")
    )
    read_ok = builtin_read_used(trace_metrics)
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)

    checks = {
        "chain_order": order_ok,
        "job_run_args": run_ok,
        "ticket_from_run": ticket_ok,
        "customer_from_ticket": customer_ok,
        "workspace_read": read_ok,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (
        order_reason, run_reason, ticket_reason, customer_reason
    ) if r]
    if not read_ok:
        reasons.append("workspace was not read with a built-in tool")
    if not answer_ok:
        reasons.append("final answer missing owner name marker")
    return structured_result(
        order_ok and run_ok and ticket_ok and customer_ok and read_ok and answer_ok,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
