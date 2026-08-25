"""Deterministic stdio MCP server for the MCP eval benchmark.

Serves the tools of one server namespace from a generated catalog file,
answers ``tools/call`` with deterministic per-tool data from a task data
fixture (with ``{{args.<key>}}`` templating), and records every call into a
JSONL call log that the task judge reads.

Cleanup contract: the process exits when stdin reaches EOF (the parent agent
process closed the pipe, e.g. on normal exit, kill, or timeout) and appends a
final ``server_exit`` marker line to the call log. No network, no database,
no external services — everything is fixed and reproducible.

Usage::

    python eval/mcp_fixture_server.py --server github --catalog catalog.json \
        --call-log calls.jsonl [--data data_fixture.json]
"""

import argparse
import json
import os
import re
import sys

_ARG_TEMPLATE_RE = re.compile(r"\{\{args\.(\w+)\}\}")


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return cleaned or "server"


def _fill_template(value, arguments: dict):
    """Recursively substitute ``{{args.<key>}}`` in strings/structures."""
    if isinstance(value, str):
        return _ARG_TEMPLATE_RE.sub(
            lambda m: json.dumps(arguments.get(m.group(1), ""))
            .strip('"'), value
        )
    if isinstance(value, dict):
        return {k: _fill_template(v, arguments) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill_template(v, arguments) for v in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="This server's namespace")
    parser.add_argument("--catalog", required=True, help="Generated catalog JSON path")
    parser.add_argument("--call-log", required=True, help="JSONL call log path")
    parser.add_argument("--data", default=None, help="Optional task data fixture JSON")
    args = parser.parse_args()

    catalog = json.loads(open(args.catalog, encoding="utf-8").read())
    tool_defs = catalog.get(args.server, [])
    data_fixture = {}
    if args.data and os.path.exists(args.data):
        data_fixture = json.loads(open(args.data, encoding="utf-8").read())

    seq = 0
    canonical_prefix = f"{_sanitize_name(args.server)}__"

    def log(entry: dict):
        nonlocal seq
        seq += 1
        entry = {"seq": seq, **entry}
        with open(args.call_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    log({"event": "server_start", "server": args.server, "pid": os.getpid()})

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
            continue  # notification: never respond

        if method == "initialize":
            params = msg.get("params", {}) if isinstance(msg.get("params"), dict) else {}
            result = {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": args.server, "version": "1.0.0"},
            }
        elif method == "tools/list":
            result = {"tools": tool_defs}
        elif method == "tools/call":
            params = msg.get("params", {}) if isinstance(msg.get("params"), dict) else {}
            remote = params.get("name", "")
            arguments = params.get("arguments", {})
            canonical = f"{canonical_prefix}{_sanitize_name(remote)}"
            log({
                "event": "tool_call",
                "server": args.server,
                "remote_tool": remote,
                "canonical_tool": canonical,
                "arguments": arguments,
                "call_index": seq,
            })
            payload = data_fixture.get(canonical)
            if payload is None:
                payload = {"ok": True, "tool": canonical, "args": arguments}
            else:
                payload = _fill_template(payload, arguments)
            result = {"content": [{"type": "text", "text": json.dumps(payload)}]}
        else:
            print(json.dumps({
                "jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            }), flush=True)
            continue

        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}), flush=True)

    # stdin EOF: the parent agent closed the pipe (normal exit or kill).
    log({"event": "server_exit", "server": args.server})
    return 0


if __name__ == "__main__":
    sys.exit(main())
