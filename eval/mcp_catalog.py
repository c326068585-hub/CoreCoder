"""Deterministic MCP tool catalog generator for the MCP eval benchmark.

``generate_tool_catalog(scale, seed, required)`` produces a fixed, repeatable
set of MCP tool definitions distributed across realistic server namespaces
(github, jira, docs, database, support, analytics). The same
``(scale, seed, required)`` always yields the identical servers, tool names,
descriptions, schemas and ordering — no unseeded randomness.

The catalog is eval-side configuration only: it is written to a temporary
config outside the task workspace and is never injected into the agent
prompt. ``required`` names are guaranteed present so each task's target tools
always exist; the remaining tools are deterministic distractors.
"""

from __future__ import annotations

import random
from typing import Iterable

# Server namespaces simulated by the benchmark.
SERVERS = ["github", "jira", "docs", "database", "support", "analytics"]


def _p(typ: str, desc: str) -> dict:
    return {"type": typ, "description": desc}


def _def(server: str, name: str, description: str, properties: dict,
         required: Iterable[str] = ()) -> dict:
    return {
        "server": server,
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
        },
    }


# ---------------------------------------------------------------------------
# Tool pool: realistic definitions per server. Descriptions are 30-120 chars,
# functionally specific, and deliberately include near-synonym overlaps so a
# future lexical retriever faces realistic noise (not "tool number 17").
# ---------------------------------------------------------------------------

_POOL: list[dict] = [
    # --- github -----------------------------------------------------------
    _def("github", "search",
         "Search GitHub for code, repositories, issues and users matching a query, returning ranked hits.",
         {"query": _p("string", "Search text"), "repo": _p("string", "Optional repo scope"),
          "limit": _p("integer", "Max results")}, ["query"]),
    _def("github", "search_code",
         "Search code across repositories and return file paths, snippets and line numbers for matches.",
         {"query": _p("string", "Code search query"), "repo": _p("string", "Scope to repo"),
          "limit": _p("integer", "Max results")}, ["query"]),
    _def("github", "get_issue",
         "Retrieve an issue by repository and number, including labels, assignees and current state.",
         {"owner": _p("string", "Repository owner"), "repo": _p("string", "Repository name"),
          "issue_number": _p("integer", "Issue number")}, ["owner", "repo", "issue_number"]),
    _def("github", "get_pull_request",
         "Fetch a pull request's metadata, review state, changed files, and linked issue references.",
         {"owner": _p("string", "Repository owner"), "repo": _p("string", "Repository name"),
          "pull_number": _p("integer", "PR number")}, ["owner", "repo", "pull_number"]),
    _def("github", "list_repositories",
         "List repositories owned by a user or organization, newest first, with star and fork counts.",
         {"owner": _p("string", "Owner"), "limit": _p("integer", "Max results")}, ["owner"]),
    _def("github", "get_commit",
         "Return commit details including author, message, changed files and check status for a SHA.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "sha": _p("string", "Commit SHA")}, ["owner", "repo", "sha"]),
    _def("github", "list_pull_requests",
         "List open or closed pull requests for a repository with title, author and review status.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "state": _p("string", "open or closed"), "limit": _p("integer", "Max results")},
         ["owner", "repo"]),
    _def("github", "get_repository_stats",
         "Return aggregate statistics for a repository: stars, forks, open issues and recent activity.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo")}, ["owner", "repo"]),
    _def("github", "get_workflow_runs",
         "List recent CI workflow runs for a repository branch, with status, duration and conclusion.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "branch": _p("string", "Branch filter"), "limit": _p("integer", "Max results")},
         ["owner", "repo"]),
    _def("github", "get_file_content",
         "Read a file's raw content from a repository at a given branch or tag.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "path": _p("string", "File path")}, ["owner", "repo", "path"]),
    _def("github", "create_issue",
         "Create a new issue in a repository with title, body and optional labels.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "title": _p("string", "Issue title"), "body": _p("string", "Issue body")},
         ["owner", "repo", "title"]),
    _def("github", "list_issues",
         "List issues filtered by state and label, with creator, milestone and comment counts.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "state": _p("string", "open or closed"), "label": _p("string", "Label filter"),
          "limit": _p("integer", "Max results")}, ["owner", "repo"]),
    _def("github", "get_release",
         "Fetch release metadata for a tag, including assets, author and published date.",
         {"owner": _p("string", "Owner"), "repo": _p("string", "Repo"),
          "tag": _p("string", "Release tag")}, ["owner", "repo", "tag"]),

    # --- jira --------------------------------------------------------------
    _def("jira", "search",
         "Search issues across projects by text, project and status, returning key, summary and assignee.",
         {"query": _p("string", "Search text"), "project": _p("string", "Project key"),
          "status": _p("string", "Status filter"), "limit": _p("integer", "Max results")},
         ["query"]),
    _def("jira", "search_issue",
         "Search issues in a project by text query and status, returning issue keys and summaries.",
         {"query": _p("string", "Search text"), "project": _p("string", "Project key"),
          "status": _p("string", "Status filter"), "limit": _p("integer", "Max results")},
         ["query"]),
    _def("jira", "get_issue",
         "Return full issue details for an issue key: description, status, priority, reporter and comments.",
         {"issue_id": _p("string", "Issue key, e.g. ALPHA-42")}, ["issue_id"]),
    _def("jira", "create_ticket",
         "Create a new ticket with summary, description, project and priority, returning the new key.",
         {"summary": _p("string", "Ticket summary"),
          "description": _p("string", "Ticket description"),
          "project": _p("string", "Project key"),
          "priority": _p("string", "Priority")}, ["summary", "project"]),
    _def("jira", "update_issue",
         "Update fields of an existing issue, such as summary, description, priority or custom fields.",
         {"issue_id": _p("string", "Issue key"), "fields": _p("object", "Field updates")},
         ["issue_id", "fields"]),
    _def("jira", "get_project",
         "Return project metadata: key, name, lead, default assignee and component list.",
         {"project_key": _p("string", "Project key")}, ["project_key"]),
    _def("jira", "list_sprints",
         "List sprints of a board by state, with start and end dates and goal summaries.",
         {"board_id": _p("integer", "Board id"), "state": _p("string", "active, future or closed")},
         ["board_id"]),
    _def("jira", "get_issue_comments",
         "Return the comment thread of an issue, newest last, with authors and timestamps.",
         {"issue_id": _p("string", "Issue key")}, ["issue_id"]),
    _def("jira", "transition_issue",
         "Move an issue through a workflow transition such as In Progress, Done or Blocked.",
         {"issue_id": _p("string", "Issue key"),
          "transition": _p("string", "Target workflow state")}, ["issue_id", "transition"]),
    _def("jira", "get_board",
         "Return board configuration: name, project, columns and default sprint settings.",
         {"board_id": _p("integer", "Board id")}, ["board_id"]),
    _def("jira", "get_issue_history",
         "Return the change history of an issue: field, from, to, author and timestamp per change.",
         {"issue_id": _p("string", "Issue key")}, ["issue_id"]),
    _def("jira", "assign_issue",
         "Assign an issue to a user by account id, returning the updated assignee.",
         {"issue_id": _p("string", "Issue key"), "assignee": _p("string", "Account id")},
         ["issue_id", "assignee"]),
    _def("jira", "get_epic",
         "Fetch epic details including scope, status and the list of linked stories.",
         {"epic_id": _p("string", "Epic key")}, ["epic_id"]),

    # --- docs ---------------------------------------------------------------
    _def("docs", "lookup_page",
         "Look up a documentation page by slug and return its rendered content and metadata.",
         {"slug": _p("string", "Page slug")}, ["slug"]),
    _def("docs", "search_pages",
         "Full-text search over documentation pages, returning titles, snippets and page ids.",
         {"query": _p("string", "Search text"), "limit": _p("integer", "Max results")},
         ["query"]),
    _def("docs", "get_doc_version",
         "Return a specific version of a document, including the change note and author.",
         {"doc_id": _p("string", "Document id"), "version": _p("integer", "Version number")},
         ["doc_id", "version"]),
    _def("docs", "list_docs",
         "List documents in a space with title, last updated date and current version.",
         {"space": _p("string", "Space key")}, ["space"]),
    _def("docs", "get_page_tree",
         "Return the hierarchical page tree of a space with parent-child relationships.",
         {"space": _p("string", "Space key")}, ["space"]),
    _def("docs", "get_page_metadata",
         "Return page metadata such as author, created and updated dates, and view count.",
         {"page_id": _p("string", "Page id")}, ["page_id"]),
    _def("docs", "list_versions",
         "List the version history of a document with authors, dates and change summaries.",
         {"doc_id": _p("string", "Document id"), "limit": _p("integer", "Max versions")},
         ["doc_id"]),
    _def("docs", "get_space_permissions",
         "Return the permission grants of a space: groups, roles and access levels.",
         {"space": _p("string", "Space key")}, ["space"]),

    # --- database -----------------------------------------------------------
    _def("database", "query_customer",
         "Return a customer record with contact details, account status and linked identifiers.",
         {"customer_id": _p("string", "Customer id"), "fields": _p("array", "Fields to include")},
         ["customer_id"]),
    _def("database", "get_invoice",
         "Fetch an invoice with line items, totals, payment status and due date.",
         {"invoice_id": _p("string", "Invoice id")}, ["invoice_id"]),
    _def("database", "query_transactions",
         "Return a customer's transaction history including payments, charges and refunds, newest first.",
         {"customer_id": _p("string", "Customer id"),
          "from_date": _p("string", "Start date"), "to_date": _p("string", "End date"),
          "limit": _p("integer", "Max results")}, ["customer_id"]),
    _def("database", "get_order",
         "Return an order with items, totals, shipping status and payment reference.",
         {"order_id": _p("string", "Order id")}, ["order_id"]),
    _def("database", "get_refund",
         "Return a refund record: amount, reason, method, status and the order it applies to.",
         {"refund_id": _p("string", "Refund id")}, ["refund_id"]),
    _def("database", "list_orders",
         "List orders for a customer filtered by status, with totals and dates.",
         {"customer_id": _p("string", "Customer id"), "status": _p("string", "Status filter"),
          "limit": _p("integer", "Max results")}, ["customer_id"]),
    _def("database", "get_subscription",
         "Return a subscription's plan, billing cycle, renewal date and cancellation state.",
         {"subscription_id": _p("string", "Subscription id")}, ["subscription_id"]),
    _def("database", "get_payment",
         "Return a payment record: amount, method, status, transaction id and invoice reference.",
         {"payment_id": _p("string", "Payment id")}, ["payment_id"]),
    _def("database", "get_customer_profile",
         "Return a customer profile with demographics, preferences and communication channels.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("database", "get_customer_account",
         "Return a customer account with billing address, payment methods and account tier.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("database", "get_customer_subscription",
         "Return a customer subscription with plan, status, renewal date and add-ons.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("database", "get_customer_invoice",
         "Return a customer invoice with line items, totals, and outstanding balance.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("database", "get_customer_payment",
         "Return a customer payment with method, amount, status and transaction reference.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("database", "get_customer_support_record",
         "Return a customer support record with tickets, resolutions and satisfaction score.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("database", "query_products",
         "Query the product catalog by category, returning name, price and availability.",
         {"category": _p("string", "Category"), "limit": _p("integer", "Max results")},
         ["category"]),
    _def("database", "get_table_schema",
         "Return the column schema of a database table: name, type, nullability and constraints.",
         {"table": _p("string", "Table name")}, ["table"]),

    # --- support -------------------------------------------------------------
    _def("support", "search_ticket",
         "Search support tickets by text, status and priority, returning ticket ids and subjects.",
         {"query": _p("string", "Search text"), "status": _p("string", "Status filter"),
          "limit": _p("integer", "Max results")}, ["query"]),
    _def("support", "get_ticket",
         "Return a support ticket with description, status, priority, owner and resolution.",
         {"ticket_id": _p("string", "Ticket id")}, ["ticket_id"]),
    _def("support", "create_ticket",
         "Open a new support ticket with subject, description, priority and requester.",
         {"subject": _p("string", "Subject"), "description": _p("string", "Description"),
          "priority": _p("string", "Priority")}, ["subject", "description"]),
    _def("support", "get_refund_status",
         "Return the refund status and amount for a given order, including processing state and settlement date.",
         {"order_id": _p("string", "Order id")}, ["order_id"]),
    _def("support", "search_refund",
         "Search refunds by order, customer or amount range, returning refund ids and statuses.",
         {"query": _p("string", "Search text"), "limit": _p("integer", "Max results")},
         ["query"]),
    _def("support", "search_order",
         "Search orders by customer, date or status, returning order ids and totals.",
         {"query": _p("string", "Search text"), "limit": _p("integer", "Max results")},
         ["query"]),
    _def("support", "get_order",
         "Return an order with items, totals, shipping status and payment reference.",
         {"order_id": _p("string", "Order id")}, ["order_id"]),
    _def("support", "get_refund",
         "Return a refund record with amount, reason, method, status and the order it applies to.",
         {"refund_id": _p("string", "Refund id")}, ["refund_id"]),
    _def("support", "list_refunds",
         "List refunds for a customer with amounts, statuses and dates, newest first.",
         {"customer_id": _p("string", "Customer id"), "limit": _p("integer", "Max results")},
         ["customer_id"]),
    _def("support", "refund_summary",
         "Summarize a customer's refund history: counts, total amounts and open refunds.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("support", "get_customer_history",
         "Return a customer's interaction history across tickets, orders and refunds.",
         {"customer_id": _p("string", "Customer id")}, ["customer_id"]),
    _def("support", "escalate_ticket",
         "Escalate a support ticket to a higher tier with a reason and target team.",
         {"ticket_id": _p("string", "Ticket id"), "reason": _p("string", "Escalation reason")},
         ["ticket_id", "reason"]),
    _def("support", "add_ticket_comment",
         "Append an internal or customer-visible comment to a support ticket.",
         {"ticket_id": _p("string", "Ticket id"), "comment": _p("string", "Comment text")},
         ["ticket_id", "comment"]),
    _def("support", "list_tickets",
         "List support tickets for a customer with status, priority and last update.",
         {"customer_id": _p("string", "Customer id"), "limit": _p("integer", "Max results")},
         ["customer_id"]),

    # --- analytics -------------------------------------------------------------
    _def("analytics", "get_metric",
         "Return a business metric over a date range, with daily values and trend direction.",
         {"metric": _p("string", "Metric name"), "from_date": _p("string", "Start"),
          "to_date": _p("string", "End"), "granularity": _p("string", "daily, weekly, monthly")},
         ["metric"]),
    _def("analytics", "get_job_run",
         "Retrieve execution status and diagnostic data for a workflow run, including failure reason.",
         {"run_id": _p("string", "Job run id")}, ["run_id"]),
    _def("analytics", "list_job_runs",
         "List recent workflow runs for a job, with status, duration and trigger.",
         {"job": _p("string", "Job name"), "limit": _p("integer", "Max results")}, ["job"]),
    _def("analytics", "get_dashboard",
         "Return the widgets and metric definitions of a dashboard by id.",
         {"dashboard_id": _p("string", "Dashboard id")}, ["dashboard_id"]),
    _def("analytics", "run_report",
         "Execute a saved report with parameters and return its result rows.",
         {"report_id": _p("string", "Report id"), "params": _p("object", "Report parameters")},
         ["report_id"]),
    _def("analytics", "get_funnel_conversion",
         "Return conversion rates across funnel stages for a date range, with step totals.",
         {"from_date": _p("string", "Start"), "to_date": _p("string", "End")},
         ["from_date", "to_date"]),
    _def("analytics", "get_retention_cohort",
         "Return cohort retention percentages by signup month and activity month.",
         {"from_date": _p("string", "Start"), "to_date": _p("string", "End")},
         ["from_date", "to_date"]),
    _def("analytics", "get_anomaly_report",
         "Return detected anomalies for a metric: timestamps, expected vs actual, and severity.",
         {"metric": _p("string", "Metric name"), "from_date": _p("string", "Start"),
          "to_date": _p("string", "End")}, ["metric"]),
    _def("analytics", "get_user_activity",
         "Return a user's activity events over a date range with timestamps and event types.",
         {"user_id": _p("string", "User id"), "from_date": _p("string", "Start"),
          "to_date": _p("string", "End")}, ["user_id"]),
    _def("analytics", "export_report",
         "Export a report in the requested format and return a download identifier.",
         {"report_id": _p("string", "Report id"), "format": _p("string", "csv, json, pdf")},
         ["report_id", "format"]),
]

# Extra nouns used only when a requested scale exceeds the static pool.
_SYNTH_NOUNS = ["deployment", "pipeline", "campaign", "segment", "warehouse",
                "integration", "release", "environment", "team", "vendor"]

_POOL_BY_SERVER: dict[str, list[dict]] = {s: [] for s in SERVERS}
for _d in _POOL:
    _POOL_BY_SERVER[_d["server"]].append(_d)

_POOL_INDEX: dict[str, dict] = {}
for _d in _POOL:
    _POOL_INDEX[f"{_d['server']}__{_d['name']}"] = _d


def catalog_def(server: str, name: str) -> dict:
    """Return the pool definition for one tool, or raise KeyError."""
    return _POOL_INDEX[f"{server}__{name}"]


def _synthesize(rng: random.Random, existing: set[str]) -> dict:
    """Deterministically synthesize a plausible extra tool when the static
    pool is exhausted (only needed above ~74 tools)."""
    while True:
        server = SERVERS[rng.randrange(len(SERVERS))]
        noun = _SYNTH_NOUNS[rng.randrange(len(_SYNTH_NOUNS))]
        kind = rng.choice(["get", "list"])
        if kind == "get":
            name = f"get_{noun}_record"
            description = (
                f"Retrieve a {noun} record with its current state, key fields, "
                f"and related references."
            )
        else:
            name = f"list_{noun}_records"
            description = (
                f"List {noun} records filtered by status and date, newest first, "
                f"with pagination."
            )
        canonical = f"{server}__{name}"
        if canonical not in existing:
            return _def(
                server, name, description,
                {"id": _p("string", "Record id"),
                 "status": _p("string", "Status filter"),
                 "limit": _p("integer", "Max results")},
                [],
            )


def generate_tool_catalog(
    scale: int,
    seed: int,
    required: Iterable[str] = (),
) -> dict[str, list[dict]]:
    """Generate ``scale`` MCP tools across the server namespaces.

    ``required`` is an iterable of canonical names (``server__tool``) that
    must be present. Deterministic for the same (scale, seed, required):
    required tools come first (in the given order), then distractors are
    added server-by-server round-robin from the static pool (and only past
    the pool, from a seeded synthesizer). Tools with zero servers are not
    emitted, so a server may be absent at very small scales.
    """
    required = list(required)
    if scale < len(required):
        raise ValueError(
            f"scale {scale} is smaller than the {len(required)} required tools"
        )

    rng = random.Random(seed)
    chosen: dict[str, dict] = {}
    for canonical in required:
        if canonical in chosen:
            continue
        server, name = canonical.split("__", 1)
        chosen[canonical] = catalog_def(server, name)

    # The seed also controls the distractor order: each server's pool is
    # shuffled deterministically, so different seeds yield different (but
    # fully reproducible) catalogs. Required tools are always present.
    per_server = {s: list(_POOL_BY_SERVER[s]) for s in SERVERS}
    for server in SERVERS:
        rng.shuffle(per_server[server])
    idx = {s: 0 for s in SERVERS}

    def next_pool_def():
        for _ in range(len(SERVERS)):
            for server in SERVERS:
                if idx[server] < len(per_server[server]):
                    d = per_server[server][idx[server]]
                    idx[server] += 1
                    return d
        return None

    while len(chosen) < scale:
        d = next_pool_def()
        if d is None:
            d = _synthesize(rng, set(chosen))
        canonical = f"{d['server']}__{d['name']}"
        if canonical not in chosen:
            chosen[canonical] = d

    ordered: list[dict] = []
    seen: set[str] = set()
    for canonical in required:  # required first, deterministic
        if canonical not in seen:
            ordered.append(chosen[canonical])
            seen.add(canonical)
    for canonical, d in chosen.items():
        if canonical not in seen:
            ordered.append(d)
            seen.add(canonical)

    out: dict[str, list[dict]] = {}
    for d in ordered:
        out.setdefault(d["server"], []).append({
            "name": d["name"],
            "description": d["description"],
            "inputSchema": d["inputSchema"],
        })
    return {server: tools for server, tools in out.items() if tools}


def catalog_tool_count(catalog: dict[str, list[dict]]) -> int:
    return sum(len(tools) for tools in catalog.values())


def catalog_server_count(catalog: dict[str, list[dict]]) -> int:
    return len(catalog)
