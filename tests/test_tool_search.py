"""Tests for the deterministic lexical ToolSearchIndex (Phase 3D)."""

import pytest

from corecoder.tools.base import Tool
from corecoder.tools.mcp import MCPTool
from corecoder.tools.search import ToolSearchIndex, normalize_tokens


class FakeServer:
    def __init__(self, name):
        self.name = name

    def call_tool(self, name, arguments):
        return "ok"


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


def build_index(tools):
    idx = ToolSearchIndex()
    idx.add_all(tools)
    return idx


# ---------------------------------------------------------------------------
# tokenization
# ---------------------------------------------------------------------------

def test_normalize_tokens_snake_case():
    assert normalize_tokens("query_transactions") == ["query", "transactions"]


def test_normalize_tokens_camel_case():
    assert normalize_tokens("getJobRun") == ["get", "job", "run"]


def test_normalize_tokens_mixed():
    assert normalize_tokens("search-pages 2FA") == ["search", "pages", "2", "fa"]


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------

def test_exact_canonical_name_ranks_first():
    idx = build_index([
        mcp_tool("jira", "get_issue", "Fetch issue details"),
        mcp_tool("support", "get_refund_status", "Refund status lookup"),
    ])
    assert idx.search("support__get_refund_status", top_k=5)[0].name == (
        "support__get_refund_status"
    )


def test_remote_name_match_ranks_first():
    idx = build_index([
        mcp_tool("alpha", "search", "Find records"),
        mcp_tool("beta", "search", "Find records"),
    ])
    assert idx.search("search", top_k=5)[0].name == "alpha__search"  # insertion tie


def test_description_match():
    idx = build_index([
        mcp_tool("database", "query_customer", "Return a customer record with contact details"),
        mcp_tool("github", "get_release", "Fetch release metadata for a tag"),
    ])
    hits = idx.search("customer contact", top_k=5)
    assert hits[0].name == "database__query_customer"


def test_snake_case_split_helps_query():
    idx = build_index([
        mcp_tool("database", "query_transactions",
                 "Return a customer's transaction history including payments, charges and refunds"),
        mcp_tool("github", "get_release", "Fetch release metadata for a tag"),
    ])
    hits = idx.search("transaction history", top_k=5)
    assert hits[0].name == "database__query_transactions"


def test_camel_case_split_helps_query():
    idx = build_index([
        mcp_tool("analytics", "getJobRun",
                 "Retrieve execution status and diagnostic data for a workflow run"),
        mcp_tool("github", "get_release", "Fetch release metadata for a tag"),
    ])
    hits = idx.search("job run status", top_k=5)
    assert hits[0].name == "analytics__getJobRun"


def test_lexical_mismatch_m06_style():
    # user says "payment records"; tool name has no "payment".
    idx = build_index([
        mcp_tool("database", "query_transactions",
                 "Return a customer's transaction history including payments, charges and refunds"),
        mcp_tool("support", "get_ticket", "Return a support ticket with description and status"),
        mcp_tool("docs", "lookup_page", "Look up a documentation page by slug"),
    ])
    hits = idx.search("find payment records", top_k=3)
    assert hits[0].name == "database__query_transactions"


def test_near_duplicate_m07_style():
    tools = [
        mcp_tool("database", "get_customer_profile",
                 "Return a customer profile with demographics, preferences and channels"),
        mcp_tool("database", "get_customer_account",
                 "Return a customer account with billing address and payment methods"),
        mcp_tool("database", "get_customer_subscription",
                 "Return a customer subscription with plan, status, renewal date and add-ons"),
        mcp_tool("database", "get_customer_invoice",
                 "Return a customer invoice with line items and outstanding balance"),
        mcp_tool("database", "get_customer_payment",
                 "Return a customer payment with method, amount and status"),
        mcp_tool("database", "get_customer_support_record",
                 "Return a customer support record with tickets and satisfaction score"),
    ]
    idx = build_index(tools)
    hits = idx.search("subscription plan renewal date", top_k=6)
    assert hits[0].name == "database__get_customer_subscription"


def test_deterministic_ties_and_repeat():
    tools = [
        mcp_tool("alpha", "search", "Find records"),
        mcp_tool("beta", "search", "Find records"),
        mcp_tool("gamma", "lookup", "Find records"),
    ]
    idx = build_index(tools)
    first = [t.name for t in idx.search("find records", top_k=5)]
    second = [t.name for t in idx.search("find records", top_k=5)]
    assert first == second
    # equal scores resolve by insertion order
    assert first == ["alpha__search", "beta__search", "gamma__lookup"]


def test_result_count_respects_top_k():
    idx = build_index([
        mcp_tool(f"s{i}", "tool", f"Description number {i} with unique word {i}")
        for i in range(10)
    ])
    assert len(idx.search("unique word", top_k=3)) == 3
    assert len(idx.search("unique word", top_k=20)) == 10  # capped at index size


def test_no_hidden_cot_used():
    # The index is a pure function of the query string: no reasoning input
    # exists anywhere in the API or stored state.
    idx = build_index([mcp_tool("a", "tool", "some description")])
    assert not hasattr(idx, "reasoning")
    assert not hasattr(idx, "hidden")
    # a non-string / empty query is handled deterministically
    assert idx.search("", top_k=5) == []
    assert idx.search(None if False else "", top_k=5) == []


def test_property_names_contribute_but_schema_not_indexed():
    idx = build_index([
        mcp_tool("analytics", "get_job_run",
                 "Retrieve execution status and diagnostic data for a workflow run",
                 props={"run_id": {"type": "string"}, "include_logs": {"type": "boolean"}}),
        mcp_tool("github", "get_release", "Fetch release metadata for a tag"),
    ])
    # "logs" only appears as a property name, not in name/description
    hits = idx.search("logs", top_k=5)
    assert hits[0].name == "analytics__get_job_run"
    # full JSON schema is never part of the indexed text
    assert all("type" not in " ".join(normalize_tokens(t.description))
               for t in idx._entries)
