"""Deterministic stdio MCP fixture server for transport tests.

Runs as a plain Python subprocess: JSON-RPC 2.0 over line-delimited stdio
(one JSON object per line on stdin/stdout). Supports ``initialize``,
``notifications/initialized``, ``tools/list`` and ``tools/call`` plus test
modes (see --help). No network, no third-party dependencies, fully
deterministic output.

Usage::

    python mcp_fixture_server.py [--name alpha] [--tools 3]
        [--tool-names search,get_user] [--notification-before-response]
        [--malformed-tools-call-once] [--exit-on-tools-call]
        [--sleep-on-tool-call SECONDS] [--stderr-noise]
"""

import argparse
import json
import sys
import time

DEFAULT_TOOL_NAMES = [
    "search",
    "get_user",
    "create_ticket",
    "update_record",
    "delete_record",
    "list_items",
    "get_metrics",
    "send_message",
]


def tool_def(name: str) -> dict:
    return {
        "name": name,
        "description": f"Deterministic fixture tool '{name}' for transport tests.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search or query text"},
                "id": {"type": "string", "description": "Record identifier"},
                "limit": {"type": "integer", "description": "Max results to return"},
            },
            "required": [],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="fixture", help="Server name")
    parser.add_argument("--tools", type=int, default=3,
                        help="Number of tools (from a fixed deterministic list)")
    parser.add_argument("--tool-names", default=None,
                        help="Comma-separated explicit tool names")
    parser.add_argument("--notification-before-response", action="store_true",
                        help="Emit one notification before every response")
    parser.add_argument("--malformed-tools-call-once", action="store_true",
                        help="First tools/call gets an invalid JSON line instead of a response")
    parser.add_argument("--exit-on-tools-call", action="store_true",
                        help="Exit the process on the first tools/call without responding")
    parser.add_argument("--sleep-on-tool-call", type=float, default=0.0,
                        help="Seconds to sleep before answering tools/call")
    parser.add_argument("--stderr-noise", action="store_true",
                        help="Write log lines to stderr (must not break stdout protocol)")
    args = parser.parse_args()

    if args.tool_names:
        tool_names = [n.strip() for n in args.tool_names.split(",") if n.strip()]
    else:
        tool_names = list(DEFAULT_TOOL_NAMES[: args.tools])
    tool_defs = [tool_def(name) for name in tool_names]

    if args.stderr_noise:
        print(f"[fixture:{args.name}] stderr noise on startup", file=sys.stderr, flush=True)

    malformed_pending = args.malformed_tools_call_once
    exit_pending = args.exit_on_tools_call

    for line in sys.stdin:
        line = line.rstrip("\n")
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        req_id = msg.get("id")
        if req_id is None:
            # Notification: never respond.
            continue

        if method == "tools/call" and exit_pending:
            # Close stdout and exit without responding: the client should
            # observe a process-exit error on the pending request.
            sys.exit(0)

        if args.stderr_noise:
            print(f"[fixture:{args.name}] log before responding", file=sys.stderr, flush=True)
        if args.notification_before_response:
            print(json.dumps({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progress": 1},
            }), flush=True)

        if method == "tools/call" and malformed_pending:
            malformed_pending = False
            print("{oops not json", flush=True)
            continue

        if method == "initialize":
            params = msg.get("params", {}) if isinstance(msg.get("params"), dict) else {}
            result = {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": args.name, "version": "1.0.0"},
            }
        elif method == "tools/list":
            result = {"tools": tool_defs}
        elif method == "tools/call":
            if args.sleep_on_tool_call > 0:
                time.sleep(args.sleep_on_tool_call)
            params = msg.get("params", {}) if isinstance(msg.get("params"), dict) else {}
            tool_name = params.get("name", "")
            arguments = params.get("arguments", {})
            text = (
                f"[fixture:{args.name}:{tool_name}] "
                f"{json.dumps(arguments, sort_keys=True)}"
            )
            result = {"content": [{"type": "text", "text": text}]}
        else:
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            }), flush=True)
            continue

        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
