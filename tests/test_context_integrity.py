"""Tests for conversation structural integrity across compression (Phase 3E).

Focus: hard_collapse / summarize must never split assistant(tool_calls) +
tool-result groups, must never fabricate assistant turns without
reasoning_content (which breaks DeepSeek thinking-mode replay), and must
always produce a legally replayable message list.
"""

from corecoder.context import ContextManager


def group(prefix, n_calls=2, reasoning="hidden chain", content="working"):
    """One assistant tool-call turn + its tool results (atomic group)."""
    ids = [f"{prefix}_{i}" for i in range(n_calls)]
    msgs = [{
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": [
            {"id": tid, "type": "function",
             "function": {"name": "tool", "arguments": "{}"}}
            for tid in ids
        ],
    }]
    for tid in ids:
        msgs.append({"role": "tool", "tool_call_id": tid,
                     "content": f"result of {tid}"})
    return msgs


def assert_replay_legal(msgs):
    """Every tool message must be owned by a preceding assistant tool_calls
    message that includes its call_id."""
    owned = set()
    for m in msgs:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                owned.add(tc["id"])
        elif m.get("role") == "tool":
            assert m.get("tool_call_id") in owned, (
                f"dangling tool result: {m.get('tool_call_id')}"
            )


def assert_no_fabricated_assistant(msgs):
    """A plain assistant message (no tool_calls) is only legal if it carries
    reasoning_content (a real thinking-mode turn). A fabricated plain
    assistant turn without reasoning_content breaks DeepSeek replay."""
    for m in msgs:
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            assert "reasoning_content" in m, "fabricated plain assistant turn"


def no_dangling_tool_results(msgs):
    """Weaker check for fixtures without assistant turns: no tool message
    may be the FIRST message (it would dangle without an owner)."""
    for i, m in enumerate(msgs):
        if m.get("role") == "tool" and i == 0:
            return False
    return True


# ---------------------------------------------------------------------------
# L3 atomic groups
# ---------------------------------------------------------------------------

def test_l3_keeps_group_whole_when_partially_in_window():
    # One user message + a 5-tool group (6 messages): the naive "last 4"
    # window starts inside the group's tool results; the repair must keep
    # the whole group (assistant + all 5 results), never dangling tools.
    msgs = [{"role": "user", "content": "u0"}]
    msgs += group("g", n_calls=5)
    ctx = ContextManager(max_tokens=100000)
    before = list(msgs)
    ctx._hard_collapse(msgs, None)
    kept = msgs[1:]  # after the [Hard context reset] user message
    assert kept == before[1:]
    assert kept[0]["role"] == "assistant"
    assert "reasoning_content" in kept[0]
    assert_replay_legal(msgs)


def test_l3_drops_group_whole_when_outside_window():
    # Many groups; the tail window covers the last two groups only.
    msgs = [{"role": "user", "content": "start"}]
    for i in range(6):
        msgs += group(f"g{i}", n_calls=2)
    ctx = ContextManager(max_tokens=100000)
    ctx._hard_collapse(msgs, None)
    assert_replay_legal(msgs)
    assert len(msgs) <= 1 + 6  # user-reset + up to two complete groups
    assert msgs[0]["content"].startswith("[Hard context reset]")


def test_l3_no_synthetic_assistant_message():
    msgs = [{"role": "user", "content": "u" * 100}]
    for i in range(4):
        msgs += group(f"g{i}")
    ctx = ContextManager(max_tokens=100000)
    ctx._hard_collapse(msgs, None)
    assert_no_fabricated_assistant(msgs)
    assert_replay_legal(msgs)


def test_l2_keeps_groups_atomic():
    msgs = [{"role": "user", "content": "u" * 100}]
    for i in range(5):
        msgs += group(f"g{i}", n_calls=2)  # 1 + 5*3 = 16 messages
    ctx = ContextManager(max_tokens=100000)
    ctx._summarize_old(msgs, None, keep_recent=8)
    assert_replay_legal(msgs)
    assert msgs[0]["content"].startswith("[Context compressed")


def test_plain_openai_without_reasoning_content_unchanged():
    # OpenAI-style: assistant tool-call turns have no reasoning_content.
    msgs = [{"role": "user", "content": "u" * 100}]
    for i in range(4):
        ids = [f"p{i}_{j}" for j in range(2)]
        msgs.append({
            "role": "assistant", "content": "work",
            "tool_calls": [
                {"id": tid, "type": "function",
                 "function": {"name": "tool", "arguments": "{}"}}
                for tid in ids
            ],
        })
        for tid in ids:
            msgs.append({"role": "tool", "tool_call_id": tid, "content": "r"})
    ctx = ContextManager(max_tokens=100000)
    ctx._hard_collapse(msgs, None)
    assert_replay_legal(msgs)


def test_complete_suffix_boundary_helper():
    ctx = ContextManager(max_tokens=100000)
    msgs = [{"role": "user", "content": "u"}] + group("a") + group("b")
    before, keep = ctx._complete_suffix(msgs, 2)
    assert keep[0]["role"] == "assistant"  # never starts with a tool result
    assert_replay_legal(before + keep)
    # the repair may exceed the requested count but only by one group
    assert len(keep) <= 2 + 2


# ---------------------------------------------------------------------------
# DeepSeek-compatible request capture (no network)
# ---------------------------------------------------------------------------

def _capture_agent_request_after_collapse():
    """Drive: thinking assistant -> tool call -> tool result -> hard collapse
    -> next request. Returns the final request messages."""
    from corecoder.agent import Agent
    from corecoder.llm import LLMResponse, ToolCall
    from corecoder.tools.context import ToolContext
    from corecoder.tools.read import ReadFileTool

    class CapturingLLM:
        def __init__(self):
            self.requests = []
            self.i = 0

        def chat(self, messages, tools=None, on_token=None,
                 trace_round=None, purpose=None):
            self.requests.append([dict(m) for m in messages])
            self.i += 1
            if purpose == "agent_reasoning" and self.i == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=[ToolCall("c1", "read_file",
                                         {"file_path": "a.py"})],
                    reasoning_content="thinking step one",
                )
            return LLMResponse(content="final answer")

    llm = CapturingLLM()
    # tiny budget: the huge tool schema of the request forces a collapse
    agent = Agent(llm=llm, tools=[ReadFileTool()], max_context_tokens=800,
                  tool_context=ToolContext("."))
    # pre-seed a large conversation so the collapse fires
    agent.messages = [
        {"role": "user", "content": "x" * 500},
        {"role": "assistant", "content": "y" * 500,
         "reasoning_content": "z" * 500},
    ]
    agent.chat("do the thing")
    return llm.requests[-1]


def test_deepseek_replay_request_legal_after_collapse():
    request = _capture_agent_request_after_collapse()
    assert_replay_legal(request)
    # no fabricated plain assistant turn was injected by the collapse; the
    # pre-seeded plain assistant turn carries reasoning_content and is legal
    assert_no_fabricated_assistant(request)


def test_reasoning_content_preserved_across_collapse():
    msgs = [{"role": "user", "content": "u"}] + group("g", reasoning="SECRET-REASON")
    ctx = ContextManager(max_tokens=100000)
    ctx._hard_collapse(msgs, None)
    kept = [m for m in msgs if m.get("role") == "assistant"]
    assert kept and kept[0]["reasoning_content"] == "SECRET-REASON"
    # reasoning is never moved into the summary/user-visible text
    flat = ContextManager._flatten(msgs)
    assert "SECRET-REASON" not in flat
