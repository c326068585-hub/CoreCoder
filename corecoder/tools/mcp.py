"""MCP (Model Context Protocol) client integration.

Connects to MCP servers via stdio transport, discovers tools dynamically,
and wraps them as CoreCoder Tool instances. Servers are configured in
``~/.corecoder/mcp.json``. If no config exists, MCP is silently skipped.

Transport model (protocol-safe, no busy loop):

    stdin writer  --(JSON-RPC line)-->  server subprocess
    server       --(JSON-RPC line)-->  dedicated reader thread
        reader thread routes responses to pending requests by ``id``,
        discards notifications (counted), and wakes all pending requests
        with a typed error when the process exits or emits malformed JSON.

Requests wait on a per-request queue with a timeout, so a hung server can
never block the agent forever.
"""

import atexit
import json
import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

from .base import ConcurrencyMode, ResourceRef, Tool, filesystem_resource

# Canonical tool names may only contain these characters so they stay
# compatible with API providers that restrict tool-name characters.
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")

# Default per-request timeout in seconds (used when a server config does
# not declare its own ``timeout``).
MCP_DEFAULT_TIMEOUT = 30.0


class MCPError(Exception):
    """Base class for MCP transport errors."""


class MCPTimeoutError(MCPError):
    """A request did not receive its response within the timeout."""


class MCPProtocolError(MCPError):
    """The server violated the JSON-RPC line protocol (e.g. invalid JSON)."""


class MCPProcessError(MCPError):
    """The server process exited or its stdio pipes closed unexpectedly."""


def _sanitize_name(name: str) -> str:
    """Sanitize a name to ``[A-Za-z0-9_-]`` (everything else -> ``_``).

    Used for server names and for the remote part of MCP tool names when
    building the canonical ``<server>__<tool>`` name. An empty result falls
    back to ``"server"`` so lookups stay deterministic.
    """
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("_")
    return cleaned or "server"


class MCPServer:
    """Manages one MCP server subprocess via JSON-RPC over stdio.

    A dedicated reader thread consumes stdout JSON lines; responses are
    routed to pending requests by ``id``, notifications are discarded and
    counted, and every request waits on its own queue with a timeout.
    """

    def __init__(
        self,
        name: str,
        command: str,
        args: list[str],
        env: dict | None = None,
        timeout: float = MCP_DEFAULT_TIMEOUT,
    ):
        self.name = name
        self.timeout = float(timeout)
        self._write_lock = threading.Lock()
        self._pending: dict[int, queue.Queue] = {}
        self._pending_lock = threading.Lock()
        self._closed = False
        self.notification_count = 0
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
            raise MCPProcessError(f"MCP server '{name}': command '{command}' not found")

        atexit.register(self.close)

        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"mcp-reader-{name}",
            daemon=True,
        )
        self._reader_thread.start()

        try:
            resp = self._request("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "CoreCoder", "version": "0.3.0"},
            })
            if "error" in resp:
                raise MCPProtocolError(
                    f"initialize failed: {resp['error']}"
                )

            self._send_notification("notifications/initialized", {})

            tools_resp = self._request("tools/list", {})
            if "error" in tools_resp:
                raise MCPProtocolError(
                    f"tools/list failed: {tools_resp['error']}"
                )

            self._tools = tools_resp.get("result", {}).get("tools", [])
        except Exception:
            self.close()
            raise

    def tools(self) -> list[dict]:
        return list(self._tools)

    def call_tool(self, name: str, arguments: dict) -> str:
        """Call one remote tool. Typed MCP errors propagate to the caller."""
        resp = self._request("tools/call", {
            "name": name,
            "arguments": arguments,
        })
        if "error" in resp:
            return f"Error: MCP tool '{name}': {resp['error']}"

        payload = resp.get("result", {})
        content = payload.get("content", [])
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
        """Terminate the subprocess, wake pending requests, join the reader.

        Idempotent; never leaves a zombie process behind.
        """
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._fail_all_pending(
            MCPProcessError(f"MCP server '{self.name}' was closed")
        )
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        thread = getattr(self, "_reader_thread", None)
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5)

    # -- request/response plumbing -----------------------------------------

    def _request(self, method: str, params: dict,
                 timeout: float | None = None) -> dict:
        """Send one JSON-RPC request and wait for its response.

        Raises MCPTimeoutError / MCPProtocolError / MCPProcessError on
        transport failure; returns the raw response dict otherwise (callers
        check the ``error`` key).
        """
        timeout = self.timeout if timeout is None else float(timeout)
        with self._write_lock:
            if self._closed:
                raise MCPProcessError(f"MCP server '{self.name}' is closed")
            self._id += 1
            req_id = self._id
            box: queue.Queue = queue.Queue(maxsize=1)
            with self._pending_lock:
                self._pending[req_id] = box
            self._write_line(json.dumps({
                "jsonrpc": "2.0", "id": req_id, "method": method, "params": params,
            }))

        try:
            msg = box.get(timeout=timeout)
        except queue.Empty:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise MCPTimeoutError(
                f"MCP server '{self.name}': request '{method}' timed out "
                f"after {timeout:.1f}s"
            )
        if isinstance(msg, Exception):
            raise msg
        return msg

    def _send_notification(self, method: str, params: dict):
        with self._write_lock:
            if self._closed:
                return
            self._write_line(json.dumps({
                "jsonrpc": "2.0", "method": method, "params": params,
            }))

    def _write_line(self, text: str):
        try:
            self._proc.stdin.write(text + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise MCPProcessError(
                f"MCP server '{self.name}' stdin closed: {e}"
            )

    def _read_loop(self):
        """Dedicated stdout reader: route responses, drop notifications."""
        while True:
            try:
                line = self._proc.stdout.readline()
            except (OSError, ValueError):
                line = ""
            if not line:
                # EOF: process exited or its stdout closed.
                self._fail_all_pending(
                    MCPProcessError(
                        f"MCP server '{self.name}' closed unexpectedly"
                    )
                )
                break
            line = line.rstrip("\n")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                # A malformed line can never satisfy a pending request; fail
                # deterministically instead of pretending it is a response.
                self._fail_all_pending(
                    MCPProtocolError(
                        f"MCP server '{self.name}' sent invalid JSON: "
                        f"{line[:200]!r}"
                    )
                )
                continue
            if not isinstance(msg, dict):
                self._fail_all_pending(
                    MCPProtocolError(
                        f"MCP server '{self.name}' sent a non-object message"
                    )
                )
                continue
            msg_id = msg.get("id")
            if msg_id is None:
                # Notification (JSON-RPC messages without an id): drop it.
                with self._pending_lock:
                    self.notification_count += 1
                continue
            with self._pending_lock:
                box = self._pending.pop(msg_id, None)
            if box is not None:
                box.put(msg)

    def _fail_all_pending(self, error: Exception):
        """Wake every pending request with a typed transport error."""
        with self._pending_lock:
            boxes = list(self._pending.values())
            self._pending.clear()
        for box in boxes:
            box.put(error)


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
        resource_config: dict | None = None,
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
        # Optional resource metadata: {"reads": [...], "writes": [...]} where
        # each entry is {"namespace": "filesystem", "argument": "<arg>"}.
        # Absent/malformed metadata never loosens the default EXCLUSIVE mode.
        self._resource_config = resource_config or {}

    # -- resource metadata -------------------------------------------------

    def _resolve_resource(self, spec: dict, arguments: dict) -> ResourceRef | None:
        """Resolve one resource spec against the call arguments.

        Returns None (conservative: caller falls back to EXCLUSIVE) when the
        spec is malformed, the argument is missing, or resolution raises.
        """
        try:
            namespace = str(spec.get("namespace", "filesystem"))
            argument = spec.get("argument")
            if not argument:
                return None
            value = arguments.get(argument)
            if value is None:
                return None
            if namespace == "filesystem":
                return filesystem_resource(str(value))
            return ResourceRef(namespace, str(value))
        except Exception:
            return None

    def concurrency_mode_for(self, arguments: dict) -> ConcurrencyMode:
        """Configured mode, downgraded to EXCLUSIVE when any declared
        resource cannot be resolved for this call (never parallelize a
        side-effecting MCP tool on incomplete metadata)."""
        base = self.concurrency_mode
        if base == ConcurrencyMode.EXCLUSIVE:
            return ConcurrencyMode.EXCLUSIVE
        for kind in ("reads", "writes"):
            for spec in (self._resource_config.get(kind) or []):
                if self._resolve_resource(spec, arguments) is None:
                    return ConcurrencyMode.EXCLUSIVE
        return base

    def _resources(self, arguments: dict, kind: str) -> set[ResourceRef]:
        refs: set[ResourceRef] = set()
        for spec in (self._resource_config.get(kind) or []):
            ref = self._resolve_resource(spec, arguments)
            if ref is not None:
                refs.add(ref)
        return refs

    def resources_read(self, arguments: dict) -> set[ResourceRef]:
        return self._resources(arguments, "reads")

    def resources_written(self, arguments: dict) -> set[ResourceRef]:
        return self._resources(arguments, "writes")

    def execute(self, **kwargs) -> str:
        """Run the remote tool. Typed transport errors become distinct
        Agent-visible error strings; the typed error remains available for
        tracing/tests at the MCPServer layer."""
        try:
            return self._server.call_tool(self.remote_name, kwargs)
        except MCPTimeoutError as e:
            return f"Error: MCP tool timed out: {self.canonical_name}: {e}"
        except MCPProtocolError as e:
            return f"Error: MCP tool protocol error: {self.canonical_name}: {e}"
        except MCPProcessError as e:
            return f"Error: MCP tool process error: {self.canonical_name}: {e}"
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

        # Optional per-tool resource metadata
        # ({"tool": {"reads": [...], "writes": [...]}}). Malformed values are
        # ignored per-tool; the tool stays EXCLUSIVE unless configured.
        resources_cfg = server_cfg.get("tool_resources", {})
        if not isinstance(resources_cfg, dict):
            print(
                f"[MCP] Warning: server '{name}' tool_resources must be an object; "
                "ignoring resource metadata",
                file=sys.stderr,
            )
            resources_cfg = {}

        # Per-server request timeout (seconds); invalid values fall back to
        # the module default with an explicit warning.
        timeout = server_cfg.get("timeout", MCP_DEFAULT_TIMEOUT)
        try:
            timeout = float(timeout)
        except (TypeError, ValueError):
            print(
                f"[MCP] Warning: server '{name}' has invalid timeout "
                f"{server_cfg.get('timeout')!r}; using {MCP_DEFAULT_TIMEOUT}",
                file=sys.stderr,
            )
            timeout = MCP_DEFAULT_TIMEOUT

        try:
            server = MCPServer(name, command, args, env, timeout=timeout)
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

            tool = MCPTool(
                server, tool_def, concurrency_mode,
                resource_config=resources_cfg.get(tool_name)
                if isinstance(resources_cfg.get(tool_name), dict) else None,
            )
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
