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
from .prompt import system_prompt
from .context import ContextManager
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
        source_tools = tools if tools is not None else DEFAULT_REGISTRY.all_tools()
        self.tools = [tool.with_context(self.tool_context) for tool in source_tools]
        # Active tool collection: the single source of truth for what the
        # model sees each round (system-prompt inventory + tools parameter).
        # Phase 3B keeps ALL tools active (built-ins + MCP). A later phase may
        # replace this with a filtered working set without touching the loop.
        self.active_tools = self.tools
        self.messages: list[dict] = []
        self.context = ContextManager(max_tokens=max_context_tokens, trace=self.trace)
        self.max_rounds = max_rounds
        self._round = 0
        self._system = system_prompt(self.active_tools, cwd=self.tool_context.cwd)
        self._approval_handler = approval_handler
        self._approval_lock = threading.Lock()
        self._scheduler_stats = SchedulerStats()
        self._tool_scheduler_stats: dict[str, ToolSchedulerStats] = {}
        self._scheduler_stats_lock = threading.Lock()
        self._agent_patches = {}
        self._agent_patches_lock = threading.Lock()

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
        agent_meta = {
            "model": getattr(self.llm, "model", None),
            "max_rounds": self.max_rounds,
            "input_len": len(user_input),
            "input_hash": TraceRedactor.content_hash(user_input),
            "memory_enabled": self.structured_memory_enabled,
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
                    self._trace_event("agent_end", status="ok")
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

            self._trace_event("agent_end", status="max_rounds")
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
            self._trace_event("agent_end", status="error")
            raise

    def _exec_tool(self, tc) -> str:
        """Execute a single tool call, returning the result string."""
        # Bind the tool_call_id to this execution context so tools (e.g.
        # AgentTool) can learn which call triggered them, thread-safely.
        with active_tool_call(tc.id):
            tool = next((t for t in self.tools if t.name == tc.name), None)
            if tool is None:
                return f"Error: unknown tool '{tc.name}'"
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
                    try:
                        return tool.execute(**kwargs)
                    except Exception as e:
                        return f"Error executing {tc.name}: {e}"
                else:
                    return f"User denied: {req.request.reason}\nCommand: {req.request.command}"
            except TypeError as e:
                return f"Error: bad arguments for {tc.name}: {e}"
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
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(8, len(batch.calls))
                ) as pool:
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

    def reset(self):
        """Clear conversation history."""
        self.messages.clear()
        self._round = 0
        self.reset_scheduler_stats()
