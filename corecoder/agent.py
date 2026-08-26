"""Core agent loop.

This is the heart of CoreCoder.  The pattern is simple:

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user

It keeps looping until the LLM responds with plain text (no tool calls),
which means it's done working and ready to report back.
"""

import concurrent.futures
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from .llm import LLM
from .tools import DEFAULT_REGISTRY
from .tools.base import (
    ConcurrencyMode,
    Tool,
    active_tool_call,
    get_active_tool_call_id,
)
from .tools.context import ToolContext
from .tools.agent import AgentTool
from .tools.search import ToolSearchIndex, _is_mcp_tool
from .tools.search_tools import SearchToolsTool
from .tools.working_set import MCPWorkingSet
from .prompt import system_prompt
from .context import ContextManager, estimate_context_tokens
from .approval import ApprovalRequest, ApprovalRequired
from .memory import StructuredTaskMemory
from .trace import (
    TraceRecorder,
    TraceRedactor,
    classify_tool_result,
    safe_tool_metadata,
)


@dataclass(frozen=True)
class ScheduledToolCall:
    index: int
    tool_call: object


@dataclass(frozen=True)
class ExecutionBatch:
    parallel: bool
    calls: list[ScheduledToolCall]
    conflict_barrier: bool = False


@dataclass
class SchedulerStats:
    parallel_batches: int = 0
    serial_batches: int = 0
    tool_calls: int = 0
    parallel_tool_calls: int = 0
    conflict_barriers: int = 0
    execution_seconds: float = 0.0
    parallel_serial_seconds: float = 0.0
    parallel_wall_seconds: float = 0.0
    estimated_seconds_saved: float = 0.0


@dataclass
class ToolSchedulerStats:
    calls: int = 0
    failures: int = 0
    execution_seconds: float = 0.0


@dataclass(frozen=True)
class ToolExecution:
    result: str
    elapsed: float


def _bind_arguments(tool: Tool, arguments: dict) -> str | None:
    """Return an error string when ``arguments`` cannot bind to the tool's
    execute() signature, else None.

    Binding is validated BEFORE execution so an internal TypeError raised by
    the tool body is never misclassified as bad arguments.
    """
    try:
        import inspect
        signature = inspect.signature(tool.execute)
        signature.bind(**arguments)
    except (TypeError, ValueError) as e:
        return str(e)
    return None


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        max_context_tokens: int = 128_000,
        max_rounds: int = 50,
        approval_handler: Callable[[ApprovalRequest], bool] | None = None,
        tool_context: ToolContext | None = None,
        trace: TraceRecorder | None = None,
        agent_id: str | None = None,
        parent_agent_id: str | None = None,
        parent_tool_call_id: str | None = None,
        structured_memory: bool = False,
        tool_disclosure: str = "all",
        mcp_top_k: int = 8,
        mcp_disclosure_budget_ratio: float = 0.20,
        mcp_working_set_max: int = 12,
    ):
        self.llm = llm
        # Tracing is configured exclusively through the Agent; a disabled
        # recorder is a no-op, so existing callers are unaffected.
        self.trace = trace or TraceRecorder.null()
        # Trace identity: the main agent is "main"; sub-agents get an
        # auto-generated "sub_<32-bit hex>" id unless one is supplied explicitly.
        if agent_id is None:
            agent_id = "main" if parent_agent_id is None else f"sub_{uuid.uuid4().hex[:8]}"
        self.agent_id = agent_id
        self.parent_agent_id = parent_agent_id
        self.parent_tool_call_id = parent_tool_call_id
        # Structured Task Memory: off by default; Agent-local state, never
        # shared with sub-agents (each sub-agent owns its own memory).
        self.structured_memory_enabled = structured_memory
        self.memory: StructuredTaskMemory | None = None
        self._last_memory_revision = 0
        if hasattr(self.llm, "trace"):
            self.llm.trace = self.trace
        if hasattr(self.llm, "trace_agent_id"):
            self.llm.trace_agent_id = self.agent_id
            self.llm.trace_parent_agent_id = self.parent_agent_id
            self.llm.trace_parent_tool_call_id = self.parent_tool_call_id
        self.tool_context = tool_context or ToolContext.default()
        # Tool disclosure: "all" (default; identical to previous behavior) or
        # "progressive" (built-ins always visible, MCP via lexical Top-K +
        # search_tools activation). Invalid values fall back to "all".
        self.tool_disclosure_mode = (
            "progressive" if tool_disclosure == "progressive" else "all"
        )
        self._disclosure_enabled = self.tool_disclosure_mode == "progressive"
        self.mcp_top_k = max(1, min(int(mcp_top_k), 20))
        self.mcp_disclosure_budget_ratio = max(0.0, min(float(mcp_disclosure_budget_ratio), 1.0))
        self.mcp_working_set_max = max(1, int(mcp_working_set_max))
        # Progressive disclosure state (progressive mode only).
        self.task_objective = ""
        self.working_set: MCPWorkingSet | None = None
        self._tool_search_index: ToolSearchIndex | None = None
        self._search_tool: SearchToolsTool | None = None
        self._mcp_fast_path = False
        self._mcp_initial_selected = 0
        self._last_active_mcp_count = -1

        source_tools = tools if tools is not None else DEFAULT_REGISTRY.all_tools()
        source_tools = list(source_tools)
        if self._disclosure_enabled:
            # search_tools is an internal capability of progressive mode.
            source_tools.append(SearchToolsTool())
        self.tools = [tool.with_context(self.tool_context) for tool in source_tools]
        self.messages: list[dict] = []
        self.context = ContextManager(max_tokens=max_context_tokens, trace=self.trace)
        self._setup_progressive_disclosure()
        # Active tool collection: the single source of truth for what the
        # model sees each round (system-prompt inventory + tools parameter).
        # ALL mode keeps every tool active; progressive mode refreshes it per
        # round from the working set (see _refresh_active_tools).
        self.active_tools = self._get_active_tools()
        self.max_rounds = max_rounds
        self._round = 0
        self._system = self._build_system(self.active_tools)
        self._approval_handler = approval_handler
        self._approval_lock = threading.Lock()
        self._scheduler_stats = SchedulerStats()
        self._tool_scheduler_stats: dict[str, ToolSchedulerStats] = {}
        self._scheduler_stats_lock = threading.Lock()
        self._agent_patches = {}
        self._agent_patches_lock = threading.Lock()
        # Per-agent thread pool for parallel tool batches (lazy; one executor
        # per Agent, never shared with sub-agents). Shut down via close().
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._executor_created = False

        # wire up sub-agent capability
        for t in self.tools:
            if isinstance(t, AgentTool):
                t._parent_agent = self
        # Compatibility: callers may retain and invoke an explicitly supplied
        # AgentTool instance. Runtime scheduling still uses the bound clones.
        if tools is not None:
            for t in tools:
                if isinstance(t, AgentTool):
                    t._parent_agent = self

    def _trace_event(self, event: str, **fields) -> None:
        """Record an event with the current round and agent identity."""
        self.trace.record(
            event,
            round=self._round,
            agent_id=self.agent_id,
            parent_agent_id=self.parent_agent_id,
            parent_tool_call_id=self.parent_tool_call_id,
            **fields,
        )

    def _build_system(self, active_tools: list[Tool]) -> str:
        """System prompt for the current active tool collection.

        Progressive mode appends a generic fallback hint (never lists hidden
        tools, never mentions any benchmark task)."""
        prompt = system_prompt(active_tools, cwd=str(self.tool_context.cwd))
        if self._disclosure_enabled:
            prompt += (
                "\n\nWhen the required external capability is not currently "
                "available, use search_tools to discover additional MCP tools."
            )
        return prompt

    def _effective_system(self) -> str:
        """Base system prompt plus the pinned memory section (if enabled)."""
        if self.memory is None:
            return self._system
        rendered = self.memory.render()
        if rendered:
            return (
                self._system
                + "\n\n## Structured Task Memory\n"
                + rendered
                + "\n\nStructured Task Memory is persistent working state that "
                "may come from before a context compression. Follow the latest "
                "pending steps, decisions and test status; if they conflict "
                "with current real tool results, trust the real results."
            )
        return self._system

    def _full_messages(self) -> list[dict]:
        return [{"role": "system", "content": self._effective_system()}] + self.messages

    def _tool_schemas(self) -> list[dict]:
        return [t.schema() for t in self.active_tools]

    # -- progressive tool disclosure -----------------------------------------

    def _setup_progressive_disclosure(self) -> None:
        """Build the MCP index, working set, and search_tools binding."""
        self._mcp_tools = [t for t in self.tools if _is_mcp_tool(t)]
        self._mcp_registry_tool_count = len(self._mcp_tools)
        if not self._disclosure_enabled or not self._mcp_tools:
            return
        self._tool_search_index = ToolSearchIndex()
        self._tool_search_index.add_all(self._mcp_tools)
        self.working_set = MCPWorkingSet(max_size=self.mcp_working_set_max)
        for tool in self.tools:
            if isinstance(tool, SearchToolsTool):
                tool.bind(self._tool_search_index, self.working_set)
                self._search_tool = tool
                break
        # Small-catalog fast path: when the complete MCP static overhead
        # (schemas + system inventory, MCP part only) fits inside the
        # disclosure budget, every MCP tool is active and no bound applies.
        overhead = self._mcp_static_overhead()
        self._mcp_fast_path = (
            overhead <= self.context.max_tokens * self.mcp_disclosure_budget_ratio
        )
        if self._mcp_fast_path:
            self.working_set.max_size = max(
                self.working_set.max_size, len(self._mcp_tools)
            )
            for tool in self._mcp_tools:
                self.working_set.add(tool)

    def _mcp_static_overhead(self) -> int:
        """Estimated tokens for ALL MCP tools (schemas + system inventory).

        Built-in tools are always visible and deliberately excluded: the
        disclosure budget compares only the MCP part.
        """
        if not self._mcp_tools:
            return 0
        schemas = [t.schema() for t in self._mcp_tools]
        prompt = system_prompt(self._mcp_tools, cwd=str(self.tool_context.cwd))
        est = estimate_context_tokens([], system_prompt=prompt, tools=schemas)
        return est["estimated_context_tokens"]

    def _get_active_tools(self) -> list[Tool]:
        """The exact tool collection exposed to the model this round."""
        if not self._disclosure_enabled:
            return self.tools
        builtins = [t for t in self.tools if not _is_mcp_tool(t)]
        mcp_active = (
            self.working_set.active_tools() if self.working_set is not None else []
        )
        return builtins + mcp_active

    def _refresh_active_tools(self) -> None:
        """Rebuild active_tools + system prompt; emit size telemetry."""
        self.active_tools = self._get_active_tools()
        self._system = self._build_system(self.active_tools)
        if self._disclosure_enabled and self.working_set is not None:
            count = len(self.working_set.names)
            if count != self._last_active_mcp_count:
                self._last_active_mcp_count = count
                self._trace_event(
                    "working_set_update",
                    metadata={"mcp_active_count": count},
                )

    def _initial_retrieval(self) -> None:
        """Seed the working set from the task objective (once per chat)."""
        if not self._disclosure_enabled or self.working_set is None:
            return
        if self._mcp_fast_path:
            return  # all MCP already active
        hits = self._tool_search_index.search(self.task_objective, top_k=self.mcp_top_k)
        activated = 0
        for tool in hits:
            if self.working_set.add(tool):
                activated += 1
        self._mcp_initial_selected = activated
        self._trace_event(
            "tool_search",
            metadata={
                "source": "initial_retrieval",
                "query_length": len(self.task_objective),
                "result_count": len(hits),
                "activated_count": activated,
                "miss": activated == 0,
            },
        )

    def _apply_search_results(self, tc) -> None:
        """Activate the tools returned by a search_tools call + telemetry."""
        if (
            not self._disclosure_enabled
            or self._search_tool is None
            or self.working_set is None
        ):
            return
        query = str(tc.arguments.get("query", "")) if tc.arguments else ""
        hits = list(self._search_tool.last_results)
        activated = 0
        for tool in hits:
            if self.working_set.add(tool):
                activated += 1
        self._trace_event(
            "tool_search",
            metadata={
                "source": "search_tools",
                "query_length": len(query),
                "result_count": len(hits),
                "activated_count": activated,
                "miss": activated == 0,
            },
        )

    def _disclosure_telemetry(self) -> dict:
        """Numbers-only disclosure telemetry for agent_start/agent_end."""
        return {
            "tool_disclosure_mode": self.tool_disclosure_mode,
            "mcp_registry_tool_count": self._mcp_registry_tool_count,
            "mcp_top_k": self.mcp_top_k,
            "mcp_working_set_max": self.mcp_working_set_max,
            "mcp_fast_path_all": self._mcp_fast_path,
            "mcp_initial_selected_count": self._mcp_initial_selected,
            "mcp_active_tool_count": (
                len(self.working_set.names)
                if self.working_set is not None
                else self._mcp_registry_tool_count
            ),
        }

    def chat(
        self,
        user_input: str,
        on_token=None,
        on_tool=None,
        on_batch=None,
    ) -> str:
        """Process one user message. May involve multiple LLM/tool rounds."""
        self._round = 0
        # Privacy-first: input text is hashed by default; a redacted preview is
        # only recorded when content tracing is explicitly enabled.
        self.task_objective = user_input
        if self._disclosure_enabled:
            # Seed the working set from the task objective (once per chat);
            # hidden tools are never revealed, only selected.
            self._initial_retrieval()
            self._refresh_active_tools()
        agent_meta = {
            "model": getattr(self.llm, "model", None),
            "max_rounds": self.max_rounds,
            "input_len": len(user_input),
            "input_hash": TraceRedactor.content_hash(user_input),
            "memory_enabled": self.structured_memory_enabled,
            **self._disclosure_telemetry(),
        }
        if self.trace.content_enabled:
            agent_meta["input_preview"] = TraceRedactor.redact_text(
                user_input[: self.trace.max_preview]
            )
        self._trace_event("agent_start", metadata=agent_meta)
        self.messages.append({"role": "user", "content": user_input})

        # Structured Task Memory: one memory per chat (per user task).
        # objective is initialized from the user input and is immutable.
        if self.structured_memory_enabled:
            self.memory = StructuredTaskMemory(objective=user_input)
            self._last_memory_revision = 0

        def _maybe_compress() -> None:
            self.context.maybe_compress(
                self.messages, self.llm, trace_round=self._round,
                system_prompt=self._effective_system(),
                tools=self._tool_schemas(),
                memory=self.memory,
            )
            if self.memory is not None and self.memory.revision != self._last_memory_revision:
                self._trace_event(
                    "memory_update",
                    metadata={**self.memory.trace_metadata(), "source": "context_summary"},
                )
                self._last_memory_revision = self.memory.revision

        try:
            _maybe_compress()

            for _ in range(self.max_rounds):
                self._round += 1
                if self._disclosure_enabled:
                    # Rebuild active tools (eviction happens here, at the
                    # round boundary, never mid-round) so schemas, system
                    # inventory and context accounting stay in sync.
                    self._refresh_active_tools()
                self._trace_event("round_start")

                resp = self.llm.chat(
                    messages=self._full_messages(),
                    tools=self._tool_schemas(),
                    on_token=on_token,
                    trace_round=self._round,
                    purpose="agent_reasoning",
                )

                # no tool calls -> LLM is done, return text
                if not resp.tool_calls:
                    self.messages.append(resp.message)
                    self._trace_event("round_end")
                    self._trace_event(
                        "agent_end", status="ok",
                        metadata=self._disclosure_telemetry(),
                    )
                    return resp.content

                # Tool calls are grouped into safe execution batches. Consecutive
                # read-only calls may run in parallel; all other calls are barriers.
                self.messages.append(resp.message)

                results = self._exec_tools_safely(
                    resp.tool_calls,
                    on_tool=on_tool,
                    on_batch=on_batch,
                )
                for tc, result in zip(resp.tool_calls, results):
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })

                # compress if tool outputs are big
                _maybe_compress()
                self._trace_event("round_end")

            self._trace_event(
                "agent_end", status="max_rounds",
                metadata=self._disclosure_telemetry(),
            )
            return "(reached maximum tool-call rounds)"
        except Exception as e:
            self._trace_event(
                "error",
                error_category="agent_exception",
                metadata={
                    "error_type": type(e).__name__,
                    "error": str(e)[:500],
                },
            )
            self._trace_event(
                "agent_end", status="error",
                metadata=self._disclosure_telemetry(),
            )
            raise
        finally:
            # Per-agent executor lifecycle: shut down after every chat; the
            # next chat (e.g. REPL reuse) recreates it lazily.
            self.close()

    def _exec_tool(self, tc) -> str:
        """Execute a single tool call, returning the result string."""
        # Bind the tool_call_id to this execution context so tools (e.g.
        # AgentTool) can learn which call triggered them, thread-safely.
        with active_tool_call(tc.id):
            # Progressive mode only executes tools currently exposed to the
            # model (the active set); a hidden MCP tool is never auto-run
            # straight from the registry. ALL mode keeps the old behavior.
            executable = (
                self.active_tools if self._disclosure_enabled else self.tools
            )
            tool = next((t for t in executable if t.name == tc.name), None)
            if tool is None:
                message = f"Error: unknown tool '{tc.name}'"
                if self._disclosure_enabled:
                    # Progressive mode never auto-executes hidden tools: the
                    # model must discover them via search_tools first.
                    message += (
                        "\nUse search_tools to discover unavailable MCP tools."
                    )
                return message
            # Validate argument binding BEFORE execution: a binding TypeError
            # is clearly "bad arguments", while a TypeError raised INSIDE the
            # tool body is a generic execution error and must never be
            # misclassified as bad arguments.
            bind_error = _bind_arguments(tool, tc.arguments)
            if bind_error is not None:
                return f"Error: bad arguments for {tc.name}: {bind_error}"
            try:
                return tool.execute(**tc.arguments)
            except ApprovalRequired as req:
                if self._approval_handler is None:
                    self._trace_approval(req.request, "blocked")
                    return f"Blocked: {req.request.reason}\nCommand: {req.request.command}"
                with self._approval_lock:
                    approved = self._approval_handler(req.request)
                self._trace_approval(
                    req.request, "approved" if approved else "denied"
                )
                if approved:
                    kwargs = dict(tc.arguments)
                    kwargs["approved"] = True
                    bind_error = _bind_arguments(tool, kwargs)
                    if bind_error is not None:
                        return f"Error: bad arguments for {tc.name}: {bind_error}"
                    try:
                        return tool.execute(**kwargs)
                    except Exception as e:
                        return f"Error executing {tc.name}: {e}"
                else:
                    return f"User denied: {req.request.reason}\nCommand: {req.request.command}"
            except Exception as e:
                return f"Error executing {tc.name}: {e}"

    def _trace_approval(self, request: ApprovalRequest, result: str) -> None:
        """Record an approval decision. The command text is never recorded."""
        self._trace_event(
            "approval",
            tool_name=request.tool_name,
            status=result,
            metadata={"risk_level": request.risk_level},
        )

    def _tool_for_call(self, tc) -> Tool | None:
        return next((t for t in self.tools if t.name == tc.name), None)

    @staticmethod
    def _mode_for_call(tool: Tool, tc) -> ConcurrencyMode:
        try:
            return tool.concurrency_mode_for(tc.arguments)
        except Exception:
            return ConcurrencyMode.EXCLUSIVE

    def _calls_conflict(self, left_call, right_call) -> bool:
        """Return True when two calls cannot safely overlap."""
        left_tool = self._tool_for_call(left_call)
        right_tool = self._tool_for_call(right_call)
        if left_tool is None or right_tool is None:
            return True
        if (
            self._mode_for_call(left_tool, left_call) == ConcurrencyMode.EXCLUSIVE
            or self._mode_for_call(right_tool, right_call) == ConcurrencyMode.EXCLUSIVE
        ):
            return True

        try:
            left_reads = left_tool.resources_read(left_call.arguments)
            left_writes = left_tool.resources_written(left_call.arguments)
            right_reads = right_tool.resources_read(right_call.arguments)
            right_writes = right_tool.resources_written(right_call.arguments)
        except Exception:
            # Invalid model arguments or buggy third-party metadata must never
            # make scheduling less safe or crash before normal tool handling.
            return True

        return any(
            left.overlaps(right)
            for left_set, right_set in (
                (left_writes, right_reads),
                (left_reads, right_writes),
                (left_writes, right_writes),
            )
            for left in left_set
            for right in right_set
        )

    def _can_join_parallel_batch(self, tc, batch: list[ScheduledToolCall]) -> bool:
        tool = self._tool_for_call(tc)
        if (
            tool is None
            or self._mode_for_call(tool, tc) == ConcurrencyMode.EXCLUSIVE
        ):
            return False
        return all(not self._calls_conflict(item.tool_call, tc) for item in batch)

    def _build_execution_batches(self, tool_calls) -> list[ExecutionBatch]:
        """Preserve call order while grouping consecutive read-only calls."""
        batches: list[ExecutionBatch] = []
        parallel_batch: list[ScheduledToolCall] = []
        next_batch_has_conflict_barrier = False

        for index, tc in enumerate(tool_calls):
            if self._can_join_parallel_batch(tc, parallel_batch):
                parallel_batch.append(ScheduledToolCall(index, tc))
                continue

            if parallel_batch:
                tool = self._tool_for_call(tc)
                conflict = (
                    tool is not None
                    and self._mode_for_call(tool, tc) != ConcurrencyMode.EXCLUSIVE
                    and any(
                        self._calls_conflict(item.tool_call, tc)
                        for item in parallel_batch
                    )
                )
                batches.append(ExecutionBatch(
                    parallel=True,
                    calls=parallel_batch,
                    conflict_barrier=next_batch_has_conflict_barrier,
                ))
                parallel_batch = []
                next_batch_has_conflict_barrier = conflict

            # A conflicting non-exclusive call starts the next candidate batch;
            # exclusive and disabled write calls remain strict serial barriers.
            tool = self._tool_for_call(tc)
            if (
                tool is not None
                and self._mode_for_call(tool, tc) != ConcurrencyMode.EXCLUSIVE
            ):
                parallel_batch.append(ScheduledToolCall(index, tc))
            else:
                batches.append(ExecutionBatch(
                    parallel=False,
                    calls=[ScheduledToolCall(index, tc)],
                    conflict_barrier=next_batch_has_conflict_barrier,
                ))
                next_batch_has_conflict_barrier = False

        if parallel_batch:
            batches.append(ExecutionBatch(
                parallel=True,
                calls=parallel_batch,
                conflict_barrier=next_batch_has_conflict_barrier,
            ))
        return batches

    def scheduler_stats(self) -> dict:
        """Return a thread-safe snapshot of scheduler diagnostics."""
        with self._scheduler_stats_lock:
            stats = asdict(self._scheduler_stats)
            stats["tools"] = {
                name: asdict(tool_stats)
                for name, tool_stats in self._tool_scheduler_stats.items()
            }
        stats["read_only_tools"] = sum(
            tool.concurrency_mode == ConcurrencyMode.READ_ONLY for tool in self.tools
        )
        stats["resource_write_tools"] = sum(
            tool.concurrency_mode == ConcurrencyMode.RESOURCE_WRITE for tool in self.tools
        )
        stats["exclusive_tools"] = sum(
            tool.concurrency_mode == ConcurrencyMode.EXCLUSIVE for tool in self.tools
        )
        serial_time = stats["parallel_serial_seconds"]
        stats["parallel_time_reduction_percent"] = (
            stats["estimated_seconds_saved"] / serial_time * 100
            if serial_time > 0
            else 0.0
        )
        return stats

    def reset_scheduler_stats(self):
        with self._scheduler_stats_lock:
            self._scheduler_stats = SchedulerStats()
            self._tool_scheduler_stats = {}

    def _record_batch_stats(
        self,
        batch: ExecutionBatch,
        elapsed: float,
        tool_seconds: float,
    ):
        effective_parallel = batch.parallel and len(batch.calls) > 1
        with self._scheduler_stats_lock:
            if effective_parallel:
                self._scheduler_stats.parallel_batches += 1
                self._scheduler_stats.parallel_tool_calls += len(batch.calls)
                self._scheduler_stats.parallel_serial_seconds += tool_seconds
                self._scheduler_stats.parallel_wall_seconds += elapsed
                self._scheduler_stats.estimated_seconds_saved += max(
                    0.0, tool_seconds - elapsed
                )
            else:
                self._scheduler_stats.serial_batches += 1
            self._scheduler_stats.tool_calls += len(batch.calls)
            self._scheduler_stats.conflict_barriers += int(batch.conflict_barrier)
            self._scheduler_stats.execution_seconds += elapsed

    @staticmethod
    def _tool_result_failed(result: str) -> bool:
        return result.startswith((
            "Error:",
            "Error executing ",
            "Blocked:",
            "User denied:",
            "Sub-agent error:",
        ))

    def _exec_tool_with_stats(self, tc) -> ToolExecution:
        args_hash = TraceRedactor.args_hash(tc.arguments)
        safe_args = safe_tool_metadata(tc.name, tc.arguments)
        self._trace_event(
            "tool_start",
            tool_call_id=tc.id,
            tool_name=tc.name,
            tool_args_hash=args_hash,
            metadata={"safe_args": safe_args} if safe_args else None,
        )
        started_at = time.monotonic()
        result = self._exec_tool(tc)
        elapsed = time.monotonic() - started_at
        status, error_category = classify_tool_result(result)
        # Progressive disclosure: a search_tools call activates its hits for
        # the next round; a successfully used MCP tool is retained.
        if self._disclosure_enabled and tc.name == "search_tools":
            self._apply_search_results(tc)
        if (
            self._disclosure_enabled
            and self.working_set is not None
            and status == "ok"
            and self.working_set.contains(tc.name)
        ):
            self.working_set.mark_used(tc.name)
        latency_ms = elapsed * 1000
        # Privacy-first: only hashes by default. A redacted preview (max 2 KB)
        # is recorded only when content tracing is explicitly enabled.
        output_preview = None
        if status not in ("blocked", "denied") and self.trace.content_enabled:
            output_preview = TraceRedactor.redact_text(result[: self.trace.max_preview])
        self._trace_event(
            "tool_end",
            tool_call_id=tc.id,
            tool_name=tc.name,
            latency_ms=latency_ms,
            status=status,
            error_category=error_category,
            output_len=len(result),
            output_hash=TraceRedactor.content_hash(result),
            output_preview=output_preview,
        )
        # Tool-derived memory: successful read/edit/write maintain the
        # deterministic files_read / files_modified state.
        if (
            self.memory is not None
            and status == "ok"
            and tc.name in ("read_file", "edit_file", "write_file")
        ):
            safe = safe_tool_metadata(tc.name, tc.arguments)
            file_path = safe.get("file_path")
            changed = False
            if file_path:
                if tc.name == "read_file":
                    changed = self.memory.record_read(str(file_path))
                else:
                    changed = self.memory.record_modified(str(file_path))
            if changed:
                self._trace_event(
                    "memory_update",
                    metadata={**self.memory.trace_metadata(), "source": "tool"},
                )
        if status == "error":
            self._trace_event(
                "error",
                tool_call_id=tc.id,
                tool_name=tc.name,
                error_category=error_category,
            )
        with self._scheduler_stats_lock:
            stats = self._tool_scheduler_stats.setdefault(
                tc.name, ToolSchedulerStats()
            )
            stats.calls += 1
            stats.failures += int(self._tool_result_failed(result))
            stats.execution_seconds += elapsed
        return ToolExecution(result=result, elapsed=elapsed)

    def _exec_tools_safely(
        self,
        tool_calls,
        on_tool=None,
        on_batch=None,
    ) -> list[str]:
        """Execute safe read batches concurrently and side-effecting calls serially."""
        results = [""] * len(tool_calls)

        for batch in self._build_execution_batches(tool_calls):
            effective_parallel = batch.parallel and len(batch.calls) > 1
            batch_meta = {
                "parallel": effective_parallel,
                "batch_size": len(batch.calls),
                "conflict_barrier": batch.conflict_barrier,
            }
            self._trace_event("batch_start", metadata=batch_meta)

            if on_batch:
                on_batch(
                    effective_parallel,
                    [item.tool_call for item in batch.calls],
                )

            for item in batch.calls:
                tc = item.tool_call
                if on_tool:
                    on_tool(tc.name, tc.arguments)

            started_at = time.monotonic()
            tool_seconds = 0.0
            if effective_parallel:
                # One executor per Agent (lazy), reused across batches: the
                # per-batch dependency barrier below still guarantees that a
                # later batch never starts before an earlier one finishes.
                pool = self._get_executor()
                future_to_index = {
                    pool.submit(
                        self._exec_tool_with_stats, item.tool_call
                    ): item.index
                    for item in batch.calls
                }
                for future in concurrent.futures.as_completed(future_to_index):
                    execution = future.result()
                    results[future_to_index[future]] = execution.result
                    tool_seconds += execution.elapsed
            else:
                for item in batch.calls:
                    execution = self._exec_tool_with_stats(item.tool_call)
                    results[item.index] = execution.result
                    tool_seconds += execution.elapsed
            self._trace_event(
                "batch_end",
                latency_ms=(time.monotonic() - started_at) * 1000,
                metadata=batch_meta,
            )
            self._record_batch_stats(
                batch,
                time.monotonic() - started_at,
                tool_seconds,
            )

        return results

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """Lazily create the Agent's thread pool (one per Agent)."""
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=8,
                thread_name_prefix=f"corecoder-{self.agent_id}",
            )
        self._executor_created = True
        return self._executor

    def close(self):
        """Shut down the per-agent executor (idempotent). Safe to call after
        every chat: the executor is recreated lazily on the next parallel
        batch, and sub-agents own their own executor."""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        self._executor_created = False

    def reset(self):
        """Clear conversation history."""
        self.messages.clear()
        self._round = 0
        self.reset_scheduler_stats()
