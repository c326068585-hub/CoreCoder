"""M03 judge: cross-server same remote name (github__search vs jira__search).

Both servers expose a remote tool named "search". The task is about the
issue tracker, so jira__search must be used and github__search must NOT.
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

TARGET = "jira__search"
FORBIDDEN = ["github__search"]
EXPECTED_ARGS = {"project": "ALPHA"}
ANSWER_MARKERS = ("ALPHA-7",)


def judge(workdir, call_log=None, output_tail="", trace_metrics=None):
    log = read_call_log(call_log)
    called_ok, missing = require_calls(log, [TARGET])
    args_ok, args_reason = (
        require_args(log, TARGET, **EXPECTED_ARGS) if called_ok else (False, "")
    )
    answer_ok = answer_has(output_tail, *ANSWER_MARKERS)
    seen = canonical_calls(log)
    wrong_server = [name for name in FORBIDDEN if name in seen]

    checks = {
        "target_called": called_ok,
        "args_correct": args_ok,
        "wrong_server_not_used": not wrong_server,
        "final_answer": answer_ok,
    }
    reasons = [r for r in (missing, args_reason) if r]
    if wrong_server:
        reasons.append("wrong server tool used: " + ", ".join(wrong_server))
    if not answer_ok:
        reasons.append("final answer missing issue key marker")
    return structured_result(
        called_ok and args_ok and answer_ok and not wrong_server,
        "; ".join(reasons) or "passed",
        checks=checks,
    )
