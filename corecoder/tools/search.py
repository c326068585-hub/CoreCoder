"""Deterministic lexical tool search for MCP progressive disclosure.

Only MCP tools are indexed — built-in tools are always visible and never
searched. The index text per tool is: canonical name, remote name,
description, and (lightly) the input-schema property names. Full JSON
schemas are deliberately NOT embedded in the search text.

Ranking is a simple deterministic lexical scorer (no embeddings, no BM25
library, no vector store):

- tokens are normalized: camelCase is split before lowercasing, then any
  non-alphanumeric run splits the rest (handles snake_case, kebab-case,
  spaces, punctuation); a light plural stem ("payments" -> "payment")
  improves description overlap without real stemming.
- score = exact canonical/remote name match bonus
        + name-token overlap * NAME_WEIGHT
        + description-token overlap * DESCRIPTION_WEIGHT
        + property-name overlap * PROPERTY_WEIGHT
        + substring bonus for partial token matches

Ties are broken by registry insertion order, so identical inputs always
produce identical rankings.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .base import Tool

# Weights (simple, deterministic, unit-testable).
NAME_WEIGHT = 4.0
DESCRIPTION_WEIGHT = 1.0
PROPERTY_WEIGHT = 0.5
SUBSTRING_BONUS = 0.5
EXACT_CANONICAL_BONUS = 50.0
EXACT_REMOTE_BONUS = 30.0

_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Query-side stop words: they carry no retrieval signal. Name tokens are
# never filtered (get/list/search are meaningful); only query tokens are.
_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "for", "with", "without", "of", "to",
    "in", "on", "at", "by", "is", "are", "was", "were", "be", "been",
    "it", "its", "this", "that", "these", "those", "from", "as", "into",
    "we", "you", "your", "their", "our", "my", "me", "they", "them", "he",
    "she", "his", "her", "do", "does", "did", "have", "has", "had", "not",
    "no", "yes", "can", "could", "will", "would", "should", "shall", "may",
    "might", "must", "about", "after", "before", "between", "during",
    "per", "via", "up", "down", "out", "off", "over", "under", "then",
    "than", "so", "if", "but", "also", "very", "just", "please", "use",
})


def _query_stems(query: str) -> set[str]:
    """Query token stems with stop words removed (deterministic)."""
    return {
        _stem(tok) for tok in normalize_tokens(query)
        if _stem(tok) not in _STOP_WORDS
    }


def normalize_tokens(text: str) -> list[str]:
    """Normalize text into search tokens (deterministic).

    ``getJobRun`` -> ``["get", "job", "run"]``
    ``query_transactions`` -> ``["query", "transactions"]``
    ``search-pages`` -> ``["search", "pages"]``
    """
    s = str(text)
    s = _CAMEL_SPLIT_RE.sub(r"\1 \2", s)  # split before lowercasing
    s = s.lower()
    return [tok for tok in _TOKEN_SPLIT_RE.split(s) if tok]


def _stem(token: str) -> str:
    """Light plural stem: trailing 's' dropped for tokens longer than 3."""
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _tokens(text: str) -> set[str]:
    return {_stem(tok) for tok in normalize_tokens(text)}


def _is_mcp_tool(tool: "Tool") -> bool:
    """MCP tools carry a server_name; built-ins never do."""
    return getattr(tool, "server_name", None) is not None


class ToolSearchIndex:
    """Lexical index over MCP tools with deterministic ranking."""

    def __init__(self) -> None:
        self._entries: list["Tool"] = []  # insertion order = tie-break order
        self._token_sets: dict[str, set[str]] = {}

    def add(self, tool: "Tool") -> None:
        """Index one MCP tool."""
        if tool.name in self._token_sets:
            return
        self._entries.append(tool)
        name_tokens = _tokens(tool.canonical_name) | _tokens(tool.remote_name)
        desc_tokens = _tokens(tool.description)
        prop_tokens: set[str] = set()
        try:
            props = (tool.parameters or {}).get("properties", {}) or {}
            for prop_name in props:
                prop_tokens |= _tokens(str(prop_name))
        except Exception:
            prop_tokens = set()
        self._token_sets[tool.name] = (name_tokens, desc_tokens, prop_tokens)

    def add_all(self, tools: Iterable["Tool"]) -> None:
        for tool in tools:
            if _is_mcp_tool(tool):
                self.add(tool)

    def __len__(self) -> int:
        return len(self._entries)

    def search(self, query: str, top_k: int = 5) -> list["Tool"]:
        """Return the top-k ranked MCP tools, deterministic."""
        top_k = max(1, min(int(top_k), len(self._entries) or 1))
        q_stems = _query_stems(query)
        if not q_stems:
            # No retrieval signal: nothing matches, deterministically.
            return []
        q_norm = query.strip().lower()

        scored: list[tuple[float, int, "Tool"]] = []
        for order, tool in enumerate(self._entries):
            name_tokens, desc_tokens, prop_tokens = self._token_sets[tool.name]
            score = 0.0

            if tool.canonical_name.lower() == q_norm:
                score += EXACT_CANONICAL_BONUS
            elif tool.remote_name.lower() == q_norm:
                score += EXACT_REMOTE_BONUS

            score += len(q_stems & name_tokens) * NAME_WEIGHT
            score += len(q_stems & desc_tokens) * DESCRIPTION_WEIGHT
            score += len(q_stems & prop_tokens) * PROPERTY_WEIGHT

            # Substring bonus (conservative): a query token that is a
            # substring of an indexed token, both length >= 3. Never the
            # reverse direction — "a" in "failure" must not inflate scores.
            all_index_tokens = name_tokens | desc_tokens | prop_tokens
            for q in q_stems:
                if len(q) >= 3 and any(
                    len(t) >= 3 and q in t for t in all_index_tokens
                ):
                    score += SUBSTRING_BONUS

            scored.append((score, order, tool))

        scored.sort(key=lambda item: (-item[0], item[1]))  # score desc, order asc
        return [tool for _, _, tool in scored[:top_k]]
