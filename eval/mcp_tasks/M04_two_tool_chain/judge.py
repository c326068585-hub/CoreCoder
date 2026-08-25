"""M04 judge: two-tool sequential chain (search_issue -> get_issue).

The second call's issue_id must come from the first call's result (ISSUE-42),
and the calls must happen in order.
"""

try:
    from eval.mcp_judge_helpers import (
        answer_has, read_call_log, require_arg_contains, require_args,
        require_calls, structured_result,
    )
except ImportError:
    from mcp_judge_helpers import (
        answer_has, read_call_log, require_arg_contains, require_args,
        require_calls, structured_result,
    )

CHAIN = ["jira__search_issue", "jira__get_issue"]
EXPECTED_SEARCH = {"project": "ALPHA"}
EXPECTED_GET = {"issue_id": "ISSUE-42"}
ANSWER_MARKERS = ("HIGH",)


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    order_ok, order_reason = require_calls(log, CHAIN)
    search_ok, search_reason = (
        require_args(log, "jira__search_issue", **EXPECTED_SEARCH)
        if order_ok else (False, "")
    )
    query_ok, query_reason = (
        require_arg_contains(log, "jira__search_issue", "query", "checkout")
        if order_ok else (False, "")
    )
    get_ok, get_reason = (
        require_args(log, "jira__get_issue", **EXPECTED_GET)
        if order_ok else (False, "")
    )
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)

    checks = {
        "chain_order": order_ok,
        "search_project": search_ok,
        "search_query": query_ok,
        "get_uses_issue_id": get_ok,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (
        order_reason, search_reason, query_reason, get_reason
    ) if r]
    if not answer_ok:
        reasons.append("final answer missing priority marker")
    return structured_result(
        order_ok and search_ok and query_ok and get_ok and answer_ok,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
