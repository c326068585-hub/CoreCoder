"""Minimal agent smoke test producing a real trace.jsonl.

Uses the real LLM.chat tracing path with a fake streaming client, so no
network or API key is needed. Run:

    python scripts/smoke_trace.py [output.jsonl]

Prints the first N trace events and the summarize_trace() aggregation.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

# allow running as ``python scripts/smoke_trace.py`` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corecoder.agent import Agent
from corecoder.llm import LLM
from corecoder.tools.context import ToolContext
from corecoder.tools.read import ReadFileTool
from corecoder.tools.write import WriteFileTool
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


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("traces/smoke.jsonl")
    ws = Path("traces/smoke_ws")
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "notes.txt").write_text("smoke trace line 1\nsmoke trace line 2\n", encoding="utf-8")

    # Real LLM class (traces llm_start/llm_end/llm_retry) with a fake client.
    llm = LLM(model="deepseek-chat", api_key="sk-smoke-dummy-key")
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: (
            _tool_stream("call_1", "read_file", '{"file_path": "notes.txt"}', 120, 30)
            if kwargs["messages"][-1]["content"] == "read notes.txt"
            else _text_stream(150, 40, "Smoke trace ", "passed.")
        )
    )))
    llm.client = fake

    rec = TraceRecorder(out_path)
    agent = Agent(
        llm=llm,
        tools=[ReadFileTool(), WriteFileTool()],
        tool_context=ToolContext(ws),
        trace=rec,
    )

    print(f"trace file: {out_path.resolve()}")
    print(f"trace_id:   {rec.trace_id}")
    print("-" * 70)
    agent.chat("read notes.txt")
    rec.close()

    events = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    print("first 12 events:")
    for ev in events[:12]:
        print("  " + json.dumps(ev, ensure_ascii=False))
    print("  ...")
    print("-" * 70)
    summary = summarize_trace(out_path)
    print("summarize_trace():")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    import json
    sys.exit(main())
