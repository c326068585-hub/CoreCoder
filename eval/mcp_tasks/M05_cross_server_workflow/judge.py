"""M05 judge: cross-server workflow (github__get_pull_request ->
jira__get_issue). The ticket id must come from the PR's result (JIRA-77).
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

CHAIN = ["github__get_pull_request", "jira__get_issue"]
EXPECTED_PR = {"owner": "acme", "repo": "checkout", "pull_number": 1042}
EXPECTED_TICKET = {"issue_id": "JIRA-77"}
ANSWER_MARKERS = ("IN_PROGRESS",)


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    order_ok, order_reason = require_calls(log, CHAIN)
    pr_ok, pr_reason = (
        require_args(log, "github__get_pull_request", **EXPECTED_PR)
        if order_ok else (False, "")
    )
    ticket_ok, ticket_reason = (
        require_args(log, "jira__get_issue", **EXPECTED_TICKET)
        if order_ok else (False, "")
    )
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)

    checks = {
        "chain_order": order_ok,
        "pr_args": pr_ok,
        "ticket_from_pr": ticket_ok,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (order_reason, pr_reason, ticket_reason) if r]
    if not answer_ok:
        reasons.append("final answer missing ticket status marker")
    return structured_result(
        order_ok and pr_ok and ticket_ok and answer_ok,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
