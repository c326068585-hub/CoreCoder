"""Phase 0.1 smoke test: real trace.jsonl with a sub-agent chain.

Simulates: Main Agent -> AgentTool(read_only) -> Sub Agent -> read_file tool
-> back to Main Agent, using the real LLM.chat tracing path with a fake
streaming client (no network, no API key). Also demonstrates a context-summary
LLM call (purpose=context_summary) and prints summarize_trace() output.

Run:
    python scripts/smoke_trace.py [output.jsonl]
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

# allow running as ``python scripts/smoke_trace.py`` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corecoder.agent import Agent
from corecoder.context import ContextManager
from corecoder.llm import LLM
from corecoder.tools.agent import AgentTool
from corecoder.tools.context import ToolContext
from corecoder.tools.grep import GrepTool
from corecoder.tools.read import ReadFileTool
from corecoder.trace import TraceRecorder, summarize_trace


# --- fake OpenAI streaming chunks ------------------------------------------
class _Usage:
    def __init__(self, p, c):
        self.prompt_tokens = p
        self.completion_tokens = c


class _FunctionDelta:
    def __init__(self, name=None, arguments=None):
        self.name = name
        self.arguments = arguments


class _ToolCallDelta:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = _FunctionDelta(name, arguments)


class _Delta:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    def __init__(self, delta):
        self.delta = delta


class _Chunk:
    def __init__(self, usage=None, choices=None):
        self.usage = usage
        self.choices = choices or []


def _text_stream(usage_p, usage_c, *parts):
    chunks = [_Chunk(choices=[_Choice(_Delta(content=p))]) for p in parts]
    chunks.append(_Chunk(usage=_Usage(usage_p, usage_c)))
    return iter(chunks)


def _tool_stream(call_id, name, args_json, usage_p, usage_c):
    return iter([
        _Chunk(choices=[_Choice(_Delta(tool_calls=[
            _ToolCallDelta(0, id=call_id, name=name)]))]),
        _Chunk(choices=[_Choice(_Delta(tool_calls=[
            _ToolCallDelta(0, arguments=args_json)]))]),
        _Chunk(usage=_Usage(usage_p, usage_c)),
    ])


class FakeCompletions:
    """Streams scripted by the last message, driving main -> sub -> tool."""

    def __init__(self):
        self.sub_used = False

    def create(self, **kwargs):
        last = kwargs["messages"][-1]
        content = str(last.get("content") or "")
        if last.get("role") == "user" and "Use the agent tool" in content:
            return _tool_stream(
                "call_main", "agent",
                '{"task": "inspect notes.txt", "mode": "read_only"}', 120, 30,
            )
        if last.get("role") == "user" and "Read-only sub-agent" in content:
            if not self.sub_used:
                self.sub_used = True
                return _tool_stream(
                    "call_sub", "read_file", '{"file_path": "notes.txt"}', 110, 25,
                )
            return _text_stream(90, 20, "Sub analysis ", "complete.")
        return _text_stream(150, 40, "Main task ", "complete.")


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("traces/smoke.jsonl")
    ws = Path("traces/smoke_ws")
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "notes.txt").write_text("smoke trace line 1\nsmoke trace line 2\n", encoding="utf-8")

    llm = LLM(model="deepseek-chat", api_key="sk-smoke-dummy-key")
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    rec = TraceRecorder(out_path)
    agent = Agent(
        llm=llm,
        tools=[ReadFileTool(), GrepTool(), AgentTool()],
        tool_context=ToolContext(ws),
        trace=rec,
    )

    print(f"trace file: {out_path.resolve()}")
    print(f"trace_id:   {rec.trace_id}")
    print("-" * 70)
    agent.chat("Use the agent tool to inspect the workspace")
    print("main agent done\n")

    # cheap context-summary demo: force compression with the same recorder
    ctx = ContextManager(max_tokens=2000, trace=rec)
    msgs = [{"role": "user", "content": f"msg {i} " + "z" * 50} for i in range(12)]
    for i in range(12):
        msgs.append({"role": "tool", "tool_call_id": f"t{i}",
                     "content": ("b" * 80 + "\n") * 25})
    ctx.maybe_compress(msgs, llm, trace_round=9)
    print("context summary demo done\n")
    rec.close()

    events = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    print("key events (agent identity + purpose):")
    shown = 0
    for ev in events:
        if ev["event"] in ("agent_start", "llm_start", "tool_start", "agent_end"):
            tags = [f"agent_id={ev.get('agent_id')}"]
            if ev.get("parent_agent_id"):
                tags.append(f"parent={ev['parent_agent_id']}")
            if ev.get("parent_tool_call_id"):
                tags.append(f"parent_call={ev['parent_tool_call_id']}")
            if ev.get("purpose"):
                tags.append(f"purpose={ev['purpose']}")
            print(f"  {ev['seq']:>2} {ev['event']:<11} {ev.get('tool_name', '') or '':<10} "
                  f"{' '.join(tags)}")
            shown += 1
        if shown >= 14:
            print("  ...")
            break
    print("-" * 70)
    summary = summarize_trace(out_path)
    print("summarize_trace():")
    for key in ("trace_id", "schema_version", "trace_complete", "metrics_available",
                "llm_calls", "reasoning_llm_calls", "summary_llm_calls", "tool_calls",
                "prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost",
                "per_agent"):
        print(f"  {key}: {summary[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
