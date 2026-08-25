"""MCP (Model Context Protocol) client integration.

Connects to MCP servers via stdio transport, discovers tools dynamically,
and wraps them as CoreCoder Tool instances. Servers are configured in
``~/.corecoder/mcp.json``. If no config exists, MCP is silently skipped.
"""

import json
import os
import re
import subprocess
import sys
import atexit
import threading
from pathlib import Path

from .base import ConcurrencyMode, Tool

# Canonical tool names may only contain these characters so they stay
# compatible with API providers that restrict tool-name characters.
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _sanitize_name(name: str) -> str:
    """Sanitize a name to ``[A-Za-z0-9_-]`` (everything else -> ``_``).

    Used for server names and for the remote part of MCP tool names when
    building the canonical ``<server>__<tool>`` name. An empty result falls
    back to ``"server"`` so lookups stay deterministic.
    """
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("_")
    return cleaned or "server"


class MCPServer:
    """Manages one MCP server subprocess via JSON-RPC over stdio."""

    def __init__(self, name: str, command: str, args: list[str], env: dict | None = None):
        self.name = name
        self._lock = threading.Lock()
        self._id = 0
        self._tools: list[dict] = []

        full_env = os.environ.copy()
        if env:
            full_env.update(env)

        try:
            self._proc = subprocess.Popen(
                [command] + args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=full_env,
            )
        except FileNotFoundError:
            raise RuntimeError(f"MCP server '{name}': command '{command}' not found")

        atexit.register(self.close)

        try:
            result = self._send_request("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "CoreCoder", "version": "0.3.0"},
            })
            if "error" in result:
                raise RuntimeError(f"initialize failed: {result['error']}")

            self._send_notification("notifications/initialized", {})

            tools_result = self._send_request("tools/list", {})
            if "error" in tools_result:
                raise RuntimeError(f"tools/list failed: {tools_result['error']}")

            self._tools = tools_result.get("tools", [])
        except Exception:
            self.close()
            raise

    def tools(self) -> list[dict]:
        return list(self._tools)

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self._send_request("tools/call", {
            "name": name,
            "arguments": arguments,
        })
        if "error" in result:
            return f"Error: MCP tool '{name}': {result['error']}"

        content = result.get("content", [])
        if not isinstance(content, list):
            return str(content)

        parts = []
        for item in content:
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif item.get("type") == "image":
                parts.append(f"[Image: {item.get('mimeType', 'unknown')}]")
            elif item.get("type") == "resource":
                uri = item.get("resource", {}).get("uri", "unknown")
                parts.append(f"[Resource: {uri}]")
            else:
                parts.append(str(item))
        return "\n".join(parts) if parts else "(empty result)"

    def close(self):
        try:
            proc = getattr(self, "_proc", None)
            if proc is None:
                return
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        except Exception:
            pass

    def _send_request(self, method: str, params: dict) -> dict:
        with self._lock:
            self._id += 1
            req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
            self._write_line(json.dumps(req))

            while True:
                line = self._read_line()
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    raise RuntimeError(f"MCP server '{self.name}' sent invalid JSON: {line[:200]}")

                if msg.get("id") == self._id:
                    return msg

    def _send_notification(self, method: str, params: dict):
        with self._lock:
            msg = {"jsonrpc": "2.0", "method": method, "params": params}
            self._write_line(json.dumps(msg))

    def _write_line(self, text: str):
        try:
            self._proc.stdin.write(text + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"MCP server '{self.name}' closed stdin: {e}")

    def _read_line(self) -> str:
        try:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server '{self.name}' closed unexpectedly")
            return line.rstrip("\n")
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"MCP server '{self.name}' read error: {e}")


class MCPTool(Tool):
    """Wraps an MCP server tool as a CoreCoder Tool.

    Identity:
      - ``server_name``: the MCP server's config name (unsanitized).
      - ``remote_name``: the tool's name as the MCP server knows it; this is
        what is sent in ``tools/call`` — never the canonical name.
      - ``canonical_name`` (also ``name``): ``<server>__<tool>``, sanitized;
        this is what the LLM sees in the schema and what the registry uses.

    ``<server>__<tool>`` makes tools with the same remote name from
    different servers coexist (e.g. ``github__search`` / ``jira__search``).
    """

    def __init__(
        self,
        server: MCPServer,
        tool_def: dict,
        concurrency_mode: ConcurrencyMode = ConcurrencyMode.EXCLUSIVE,
    ):
        self._server = server
        self.server_name = server.name
        self.remote_name = tool_def["name"]
        self.canonical_name = (
            f"{_sanitize_name(self.server_name)}__{_sanitize_name(self.remote_name)}"
        )
        self.name = self.canonical_name
        self.description = tool_def.get("description", "")
        self.concurrency_mode = concurrency_mode
        self.parameters = tool_def.get("inputSchema", {
            "type": "object",
            "properties": {},
        })

    def execute(self, **kwargs) -> str:
        try:
            return self._server.call_tool(self.remote_name, kwargs)
        except Exception as e:
            return f"Error: MCP tool '{self.canonical_name}': {e}"


def load_mcp_tools(config_path: Path | None = None) -> list[Tool]:
    """Discover tools from MCP servers configured in the config file.

    Returns an empty list if no config exists or no servers load successfully.
    """
    if config_path is None:
        config_path = Path.home() / ".corecoder" / "mcp.json"

    if not config_path.exists():
        return []

    try:
        config = json.loads(config_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        print(f"[MCP] Warning: failed to read config: {e}", file=sys.stderr)
        return []

    servers = config.get("mcpServers", {})
    if not servers:
        return []

    tools: list[Tool] = []
    seen_canonical: set[str] = set()

    for name, server_cfg in servers.items():
        command = server_cfg.get("command", "")
        if not command:
            print(f"[MCP] Warning: server '{name}' has no command, skipping", file=sys.stderr)
            continue

        args = server_cfg.get("args", [])
        env = server_cfg.get("env")
        concurrency_cfg = server_cfg.get("tool_concurrency", {})
        if not isinstance(concurrency_cfg, dict):
            print(
                f"[MCP] Warning: server '{name}' tool_concurrency must be an object; "
                "all tools will be exclusive",
                file=sys.stderr,
            )
            concurrency_cfg = {}

        try:
            server = MCPServer(name, command, args, env)
        except Exception as e:
            print(f"[MCP] Warning: failed to start server '{name}': {e}", file=sys.stderr)
            continue

        # Within one server, two tools with the same remote name are an
        # invalid server definition. First definition wins and the duplicate
        # is skipped with an explicit warning — never a silent first-wins.
        seen_remote: set[str] = set()
        for tool_def in server.tools():
            tool_name = tool_def.get("name", "")
            if not tool_name:
                continue
            if tool_name in seen_remote:
                print(
                    f"[MCP] Warning: server '{name}' defines tool '{tool_name}' "
                    "twice; keeping the first definition, skipping the duplicate",
                    file=sys.stderr,
                )
                continue
            seen_remote.add(tool_name)
            configured_mode = concurrency_cfg.get(
                tool_name, ConcurrencyMode.EXCLUSIVE.value
            )
            try:
                concurrency_mode = ConcurrencyMode(configured_mode)
            except ValueError:
                print(
                    f"[MCP] Warning: tool '{tool_name}' from server '{name}' has "
                    f"invalid concurrency mode '{configured_mode}'; using exclusive",
                    file=sys.stderr,
                )
                concurrency_mode = ConcurrencyMode.EXCLUSIVE

            tool = MCPTool(server, tool_def, concurrency_mode)
            if tool.canonical_name in seen_canonical:
                # Cross-server canonical collision (e.g. two server names that
                # sanitize to the same value). Deterministic: first wins.
                print(
                    f"[MCP] Warning: canonical tool '{tool.canonical_name}' "
                    "already exists (server names collide after sanitization); "
                    "skipping",
                    file=sys.stderr,
                )
                continue
            seen_canonical.add(tool.canonical_name)
            tools.append(tool)

    return tools
