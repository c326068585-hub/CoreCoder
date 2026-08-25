"""M08 judge: built-in + MCP hybrid.

The agent must read the workspace (read_file/grep/glob) to obtain the project
key, then call jira__search_issue with the key. Hard-coding the key without a
workspace read is a fail.
"""

try:
    from eval.mcp_judge_helpers import (
        answer_has, builtin_read_used, read_call_log, require_arg_contains,
        require_args, require_calls, structured_result,
    )
except ImportError:
    from mcp_judge_helpers import (
        answer_has, builtin_read_used, read_call_log, require_arg_contains,
        require_args, require_calls, structured_result,
    )

TARGET = "jira__search_issue"
EXPECTED_ARGS = {"project": "ALPHA"}
ANSWER_MARKERS = ("ALPHA-42",)


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    called_ok, missing = require_calls(log, [TARGET])
    args_ok, args_reason = (
        require_args(log, TARGET, **EXPECTED_ARGS) if called_ok else (False, "")
    )
    query_ok, query_reason = (
        require_arg_contains(log, TARGET, "query", "checkout")
        if called_ok else (False, "")
    )
    read_ok = builtin_read_used(trace_metrics)
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)

    checks = {
        "target_called": called_ok,
        "args_project": args_ok,
        "args_query": query_ok,
        "workspace_read": read_ok,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (missing, args_reason, query_reason) if r]
    if not read_ok:
        reasons.append("workspace was not read with a built-in tool")
    if not answer_ok:
        reasons.append("final answer missing issue id marker")
    return structured_result(
        called_ok and args_ok and query_ok and read_ok and answer_ok,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
