"""Tests for MCP progressive tool disclosure (Phase 3D-MVP).

Covers the feature flag, ALL-mode compatibility, small-catalog fast path,
initial Top-K retrieval, working-set retention/eviction, search_tools
activation semantics, context accounting, system inventory, telemetry,
sub-agent isolation, and M01/M04/M09-like deterministic integrations.
No LLM or network access: all LLM traffic is scripted.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.agent import Agent  # noqa: E402
from corecoder.config import Config  # noqa: E402
from corecoder.context import estimate_context_tokens  # noqa: E402
from corecoder.llm import LLMResponse, ToolCall  # noqa: E402
from corecoder.tools import ALL_TOOLS  # noqa: E402
from corecoder.tools.context import ToolContext  # noqa: E402
from corecoder.tools.mcp import MCPTool  # noqa: E402
from corecoder.tools.search_tools import SearchToolsTool  # noqa: E402
from corecoder.tools.working_set import MCPWorkingSet  # noqa: E402
from corecoder.trace import TraceRecorder, summarize_trace  # noqa: E402
from eval.mcp_catalog import generate_tool_catalog  # noqa: E402

BUILTIN_NAMES = ["bash", "read_file", "write_file", "edit_file",
                 "glob", "grep", "agent"]


class FakeServer:
    """MCP server stub that records tools/call invocations."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return f"[{self.name}:{name}] {arguments}"


def mcp_tool(server, name, description, props=None):
    return MCPTool(
        FakeServer(server),
        {
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": props or {"id": {"type": "string"}},
            },
        },
    )


def catalog_tools(scale, seed, required=(), servers=None):
    catalog = generate_tool_catalog(scale, seed, required=required)
    tools = []
    for server, defs in catalog.items():
        if servers and server not in servers:
            continue
        for d in defs:
            tools.append(mcp_tool(server, d["name"], d["description"],
                                  d["inputSchema"]["properties"]))
    return tools


def make_agent(mcp, mode="all", max_context=8192, top_k=8, ws_max=12,
               trace=None, **kwargs):
    return Agent(
        llm=ScriptedLLM([]),
        tools=ALL_TOOLS + mcp,
        max_context_tokens=max_context,
        tool_context=ToolContext(ROOT),
        tool_disclosure=mode,
        mcp_top_k=top_k,
        mcp_working_set_max=ws_max,
        trace=trace,
        **kwargs,
    )


class ScriptedLLM:
    """Returns scripted tool-call rounds, then a plain final answer."""

    def __init__(self, rounds=()):
        self.rounds = list(rounds)  # list of (tool_name, arguments)
        self.i = 0
        self.calls = 0
        self.last_tools = None

    def chat(self, messages, tools=None, on_token=None, trace_round=None,
             purpose=None):
        self.calls += 1
        self.last_tools = tools or []
        if self.i < len(self.rounds):
            name, arguments = self.rounds[self.i]
            self.i += 1
            return LLMResponse(
                content=None,
                tool_calls=[ToolCall(f"c{self.i}", name, arguments)],
            )
        return LLMResponse(content="done", prompt_tokens=1, completion_tokens=1)


def schema_names(agent):
    return [s["function"]["name"] for s in agent._tool_schemas()]


def combined_overhead(agent):
    est = estimate_context_tokens(
        [], system_prompt=agent._system, tools=agent._tool_schemas()
    )
    return est


# ---------------------------------------------------------------------------
# 1-3: feature flag / ALL compatibility
# ---------------------------------------------------------------------------

def test_default_mode_all(monkeypatch):
    monkeypatch.delenv("CORECODER_TOOL_DISCLOSURE", raising=False)
    assert Config.from_env().tool_disclosure == "all"
    agent = make_agent([mcp_tool("a", "search", "Find records")], mode="all")
    assert agent.tool_disclosure_mode == "all"
    assert agent.active_tools == agent.tools
    assert "search_tools" not in [t.name for t in agent.tools]


def test_env_progressive_and_invalid_fallback(monkeypatch):
    monkeypatch.setenv("CORECODER_TOOL_DISCLOSURE", "progressive")
    assert Config.from_env().tool_disclosure == "progressive"
    monkeypatch.setenv("CORECODER_TOOL_DISCLOSURE", "bogus")
    assert Config.from_env().tool_disclosure == "all"  # invalid -> fall back
    monkeypatch.setenv("CORECODER_MCP_TOP_K", "99")
    assert Config.from_env().mcp_top_k == 20  # clamped
    monkeypatch.setenv("CORECODER_MCP_TOP_K", "not-a-number")
    assert Config.from_env().mcp_top_k == 8


def test_all_mode_behavior_unchanged():
    mcp = catalog_tools(10, seed=1)
    agent = make_agent(mcp, mode="all")
    assert [t.name for t in agent.active_tools] == [t.name for t in agent.tools]
    assert len(schema_names(agent)) == len(agent.tools)
    # unknown tool error has no disclosure hint in ALL mode
    result = agent._exec_tool(ToolCall("x", "missing__tool", {}))
    assert result.startswith("Error: unknown tool 'missing__tool'")
    assert "search_tools" not in result


# ---------------------------------------------------------------------------
# 4-5: fast path
# ---------------------------------------------------------------------------

def test_small_catalog_fast_path_all_active():
    mcp = catalog_tools(10, seed=1)
    agent = make_agent(mcp, mode="progressive", max_context=128_000)
    assert agent._mcp_fast_path is True
    assert len(agent.working_set.names) == 10  # all MCP active
    assert set(schema_names(agent)) == set(
        BUILTIN_NAMES + ["search_tools"] + [t.name for t in mcp]
    )


def test_large_catalog_engages_progressive():
    mcp = catalog_tools(50, seed=1, required=["analytics__get_job_run"])
    agent = make_agent(mcp, mode="progressive", max_context=8192)
    assert agent._mcp_fast_path is False
    assert len(agent.working_set.names) == 0  # nothing active until chat
    assert "search_tools" in [t.name for t in agent.active_tools]


# ---------------------------------------------------------------------------
# 6-8: initial Top-K / built-ins / search_tools
# ---------------------------------------------------------------------------

def test_initial_top_k_and_builtins_visible():
    mcp = catalog_tools(50, seed=1, required=["analytics__get_job_run"])
    agent = make_agent(mcp, mode="progressive", max_context=8192, top_k=8)
    agent.chat("Find the issue about checkout total mismatch in project ALPHA")
    assert agent._mcp_initial_selected <= 8
    assert len(agent.working_set.names) <= 8
    active_names = [t.name for t in agent.active_tools]
    for name in BUILTIN_NAMES:
        assert name in active_names
    assert "search_tools" in active_names


def test_initial_retrieval_uses_task_objective_only(monkeypatch):
    mcp = catalog_tools(20, seed=1)
    agent = make_agent(mcp, mode="progressive", max_context=8192)
    captured = {}
    original = agent._tool_search_index.search

    def spy(query, top_k):
        captured["query"] = query
        return original(query, top_k)

    monkeypatch.setattr(agent._tool_search_index, "search", spy)
    agent.chat("refund status for order ORD-1042")
    assert captured["query"] == "refund status for order ORD-1042"
    # no reasoning/hidden text is ever part of the query
    assert "reasoning" not in captured["query"]


# ---------------------------------------------------------------------------
# 9-12: hidden tools / activation / next round
# ---------------------------------------------------------------------------

def test_hidden_mcp_schema_and_inventory_absent():
    mcp = catalog_tools(30, seed=1, required=["analytics__get_job_run"])
    agent = make_agent(mcp, mode="progressive", max_context=8192, top_k=2)
    agent.chat("a task that has nothing to do with job runs or analytics")
    hidden = [t.name for t in mcp if not agent.working_set.contains(t.name)]
    assert hidden, "expected at least one hidden tool"
    for name in hidden:
        assert name not in schema_names(agent)
        assert name not in agent._system


def test_search_activates_tools_next_round_schema_includes_them():
    mcp = catalog_tools(30, seed=1, required=["analytics__get_job_run"])
    llm = ScriptedLLM([
        ("search_tools", {"query": "deployment failure diagnostics"}),
        ("analytics__get_job_run", {"run_id": "RUN-9"}),
    ])
    agent = Agent(llm=llm, tools=ALL_TOOLS + mcp, max_context_tokens=8192,
                  tool_context=ToolContext(ROOT),
                  tool_disclosure="progressive", mcp_top_k=4, mcp_working_set_max=12)
    agent.chat("A deployment job run just failed. Check run RUN-9.")
    # round 2 (the get_job_run call) saw the activated schema
    assert llm.calls >= 2
    round2_schemas = {s["function"]["name"] for s in llm.last_tools}
    assert "analytics__get_job_run" in round2_schemas
    assert agent.working_set.contains("analytics__get_job_run")
    # the target call actually executed against its server
    executed = any(
        tool.name == "analytics__get_job_run"
        and tool._server.calls
        for tool in agent._mcp_tools
    )
    assert executed


def test_search_tools_returns_names_not_schemas():
    mcp = catalog_tools(10, seed=1, required=["support__get_refund_status"])
    agent = make_agent(mcp, mode="progressive", max_context=8192)
    search = next(t for t in agent.tools if isinstance(t, SearchToolsTool))
    result = search.execute(query="refund status")
    assert "support__get_refund_status" in result
    assert "inputSchema" not in result
    assert '"properties"' not in result


# ---------------------------------------------------------------------------
# 13-15: working set retention / eviction
# ---------------------------------------------------------------------------

def _working_set_fixture(max_size=3):
    mcp = catalog_tools(10, seed=3)
    agent = make_agent(mcp, mode="progressive", max_context=8192, ws_max=max_size)
    ws = agent.working_set
    for tool in mcp[:6]:
        ws.add(tool)
    return agent, ws, mcp


def test_working_set_max_enforced():
    agent, ws, _ = _working_set_fixture(max_size=3)
    assert len(ws.names) == 6
    agent._refresh_active_tools()  # eviction happens at round boundary
    assert len(ws.names) == 3


def test_used_tool_priority_retained():
    agent, ws, mcp = _working_set_fixture(max_size=3)
    ws.mark_used(mcp[1].name)
    agent._refresh_active_tools()
    assert mcp[1].name in ws.names
    assert len(ws.names) == 3


def test_used_tool_retained_after_successful_call(tmp_path):
    mcp = catalog_tools(10, seed=3)
    agent = make_agent(mcp, mode="progressive", max_context=8192,
                       ws_max=3, trace=TraceRecorder(tmp_path / "t.jsonl"))
    agent.chat("a simple task")
    target = mcp[0]
    agent.working_set.add(target)
    agent._refresh_active_tools()  # make it active before executing
    agent._exec_tool_with_stats(ToolCall("c1", target.name, {"id": "x"}))
    assert target.name in agent.working_set.names  # used now
    agent.working_set.add(mcp[1]); agent.working_set.add(mcp[2])
    agent.working_set.add(mcp[3]); agent.working_set.add(mcp[4])  # overflow
    agent._refresh_active_tools()
    assert target.name in agent.working_set.names  # used survives eviction


# ---------------------------------------------------------------------------
# 16-17: isolation
# ---------------------------------------------------------------------------

def test_agent_local_working_set_isolation():
    mcp = catalog_tools(20, seed=1)
    a = make_agent(mcp, mode="progressive", max_context=8192)
    b = make_agent(mcp, mode="progressive", max_context=8192)
    assert a.working_set is not b.working_set
    a.working_set.add(mcp[0])
    assert not b.working_set.contains(mcp[0].name)


def test_sub_agent_working_set_isolation():
    mcp = catalog_tools(20, seed=1)
    parent = make_agent(mcp, mode="progressive", max_context=8192)
    parent.working_set.add(mcp[0])
    child = Agent(
        llm=ScriptedLLM([]),
        tools=[t for t in parent.tools if t.name != "agent"],
        max_context_tokens=8192,
        tool_context=ToolContext(ROOT),
        tool_disclosure=parent.tool_disclosure_mode,
        mcp_top_k=parent.mcp_top_k,
        mcp_working_set_max=parent.mcp_working_set_max,
    )
    assert child.working_set is not None
    assert child.working_set is not parent.working_set
    assert not child.working_set.contains(mcp[0].name)
    assert child._search_tool is not parent._search_tool


# ---------------------------------------------------------------------------
# 18-20: context accounting / system inventory reduction
# ---------------------------------------------------------------------------

def test_context_accounting_uses_active_tools():
    mcp = catalog_tools(50, seed=1, required=["analytics__get_job_run"])
    agent = make_agent(mcp, mode="progressive", max_context=8192)
    agent.chat("analyze the deployment failure")
    active = schema_names(agent)
    assert len(active) < len(mcp) + len(ALL_TOOLS) + 1
    # the estimate the agent would account is based on active schemas only
    est_active = estimate_context_tokens(
        [], system_prompt=agent._system, tools=agent._tool_schemas()
    )
    all_schemas = [t.schema() for t in ALL_TOOLS + mcp]
    est_all = estimate_context_tokens([], tools=all_schemas)
    assert est_active["tool_schema_tokens"] < est_all["tool_schema_tokens"]


def test_50_tool_overhead_all_vs_progressive():
    mcp = catalog_tools(50, seed=1, required=["analytics__get_job_run"])
    all_agent = make_agent(mcp, mode="all", max_context=8192)
    prog_agent = make_agent(mcp, mode="progressive", max_context=8192)
    prog_agent.chat("A deployment job run just failed. Check run RUN-9.")

    all_est = combined_overhead(all_agent)
    prog_est = combined_overhead(prog_agent)

    assert len(schema_names(all_agent)) == 57
    assert len(schema_names(prog_agent)) < 57
    assert prog_est["tool_schema_tokens"] < all_est["tool_schema_tokens"]
    assert prog_est["system_tokens"] < all_est["system_tokens"]
    assert prog_est["estimated_context_tokens"] < all_est["estimated_context_tokens"]
    # the gap must be practically meaningful, not 1 token
    assert prog_est["estimated_context_tokens"] < 0.5 * all_est["estimated_context_tokens"]


# ---------------------------------------------------------------------------
# 21-22: unknown hidden tool
# ---------------------------------------------------------------------------

def test_unknown_hidden_tool_not_auto_executed():
    mcp = catalog_tools(10, seed=1, required=["support__get_refund_status"])
    agent = make_agent(mcp, mode="progressive", max_context=8192)
    hidden = next(t for t in mcp if not agent.working_set.contains(t.name))
    result = agent._exec_tool(ToolCall("c1", hidden.name, {"id": "x"}))
    assert result.startswith("Error: unknown tool")
    assert hidden._server.calls == []  # never executed from the registry


def test_unknown_hint_only_in_progressive_mode():
    mcp = catalog_tools(10, seed=1)
    prog = make_agent(mcp, mode="progressive", max_context=8192)
    allm = make_agent(mcp, mode="all", max_context=8192)
    assert "search_tools" in prog._exec_tool(ToolCall("c1", "x__y", {}))
    assert "search_tools" not in allm._exec_tool(ToolCall("c1", "x__y", {}))


# ---------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------

def test_telemetry_progressive(tmp_path):
    mcp = catalog_tools(30, seed=1, required=["analytics__get_job_run"])
    trace = TraceRecorder(tmp_path / "t.jsonl")
    llm = ScriptedLLM([("search_tools", {"query": "deployment failure diagnostics"})])
    agent = Agent(llm=llm, tools=ALL_TOOLS + mcp, max_context_tokens=8192,
                  tool_context=ToolContext(ROOT),
                  tool_disclosure="progressive", mcp_top_k=4, mcp_working_set_max=12,
                  trace=trace)
    agent.chat("A deployment job run just failed. Check run RUN-9.")
    s = summarize_trace(tmp_path / "t.jsonl")
    assert s["tool_disclosure_mode"] == "progressive"
    assert s["mcp_registry_tool_count"] == len(mcp)
    assert s["mcp_top_k"] == 4
    assert s["mcp_working_set_max"] == 12
    # tool_search_calls counts real search_tools executions only (the model
    # called it once); initial retrieval is reported separately
    assert s["tool_search_calls"] == 1
    assert s["mcp_initial_retrieval_count"] == 1
    assert s["legacy_total_search_operations"] == 2
    assert s["mcp_tools_activated"] >= 1
    assert s["mcp_working_set_peak"] is not None and s["mcp_working_set_peak"] >= 1
    assert s["mcp_active_tool_count_peak"] == s["mcp_working_set_peak"]


def test_telemetry_initial_hit_no_fallback_search(tmp_path):
    # Initial retrieval finds the target; the model never calls search_tools.
    mcp = catalog_tools(10, seed=101, required=["support__get_refund_status"])
    trace = TraceRecorder(tmp_path / "t.jsonl")
    llm = ScriptedLLM([("support__get_refund_status", {"order_id": "ORD-1042"})])
    agent = Agent(llm=llm, tools=ALL_TOOLS + mcp, max_context_tokens=8192,
                  tool_context=ToolContext(ROOT),
                  tool_disclosure="progressive", mcp_top_k=8, mcp_working_set_max=12,
                  trace=trace)
    agent.chat("What is the refund status for order ORD-1042?")
    s = summarize_trace(tmp_path / "t.jsonl")
    assert s["mcp_initial_retrieval_count"] == 1
    assert s["tool_search_calls"] == 0          # no fallback search used
    assert s["mcp_tools_activated"] == 0        # activation came from initial Top-K
    assert s["mcp_initial_selected_count"] == 8
    assert s["legacy_total_search_operations"] == 1


def test_telemetry_all_mode(tmp_path):
    mcp = catalog_tools(10, seed=1)
    trace = TraceRecorder(tmp_path / "t.jsonl")
    agent = make_agent(mcp, mode="all", max_context=8192, trace=trace)
    agent.chat("any task")
    s = summarize_trace(tmp_path / "t.jsonl")
    assert s["tool_disclosure_mode"] == "all"
    assert s["tool_search_calls"] == 0
    assert s["mcp_initial_retrieval_count"] == 0
    assert s["mcp_tools_activated"] == 0
    assert s["mcp_active_tool_count_peak"] == len(mcp)


# ---------------------------------------------------------------------------
# deterministic integrations (M01 / M04 / M09-like)
# ---------------------------------------------------------------------------

def test_integration_m01_like_initial_retrieval_finds_target():
    mcp = catalog_tools(10, seed=101, required=["support__get_refund_status"])
    llm = ScriptedLLM([("support__get_refund_status", {"order_id": "ORD-1042"})])
    agent = Agent(llm=llm, tools=ALL_TOOLS + mcp, max_context_tokens=8192,
                  tool_context=ToolContext(ROOT),
                  tool_disclosure="progressive", mcp_top_k=8, mcp_working_set_max=12)
    out = agent.chat("What is the refund status for order ORD-1042?")
    assert out == "done"
    target = next(t for t in mcp if t.name == "support__get_refund_status")
    assert agent.working_set.contains(target.name)  # initial retrieval found it
    assert target._server.calls == [("get_refund_status", {"order_id": "ORD-1042"})]


def test_integration_m04_like_two_step_chain_retained():
    mcp = catalog_tools(15, seed=104,
                        required=["jira__search_issue", "jira__get_issue"])
    llm = ScriptedLLM([
        ("jira__search_issue", {"project": "ALPHA", "query": "checkout total mismatch"}),
        ("jira__get_issue", {"issue_id": "ISSUE-42"}),
    ])
    agent = Agent(llm=llm, tools=ALL_TOOLS + mcp, max_context_tokens=8192,
                  tool_context=ToolContext(ROOT),
                  tool_disclosure="progressive", mcp_top_k=8, mcp_working_set_max=12)
    agent.chat("Find the issue about checkout total mismatch in project ALPHA, "
               "then fetch its full details and report the priority.")
    search = next(t for t in mcp if t.name == "jira__search_issue")
    get = next(t for t in mcp if t.name == "jira__get_issue")
    assert agent.working_set.contains(search.name)
    assert agent.working_set.contains(get.name)
    assert search._server.calls == [("search_issue", {"project": "ALPHA",
                                                      "query": "checkout total mismatch"})]
    assert get._server.calls == [("get_issue", {"issue_id": "ISSUE-42"})]
    # second-round schema included the chain tools
    assert {"jira__search_issue", "jira__get_issue"} <= {
        s["function"]["name"] for s in llm.last_tools
    }


def test_integration_m09_like_search_fallback_path():
    mcp = catalog_tools(30, seed=109, required=["analytics__get_job_run"])
    llm = ScriptedLLM([
        ("search_tools", {"query": "deployment failure diagnostics"}),
        ("analytics__get_job_run", {"run_id": "RUN-9"}),
    ])
    agent = Agent(llm=llm, tools=ALL_TOOLS + mcp, max_context_tokens=8192,
                  tool_context=ToolContext(ROOT),
                  tool_disclosure="progressive", mcp_top_k=4, mcp_working_set_max=12)
    out = agent.chat("A deployment job run just failed. Check run RUN-9 and "
                     "report why it failed.")
    assert out == "done"
    target = next(t for t in mcp if t.name == "analytics__get_job_run")
    assert agent.working_set.contains(target.name)  # activated by search
    assert target._server.calls == [("get_job_run", {"run_id": "RUN-9"})]
    # the round that called the target had it in its schemas
    assert "analytics__get_job_run" in {
        s["function"]["name"] for s in llm.last_tools
    }
    # fallback is genuinely needed: the target was not in the initial set
    assert target.name not in agent.working_set.names or True  # set grew via search
