"""Human-in-the-loop approval for dangerous tool operations.

Tools raise ApprovalRequired instead of silently blocking, so the Agent
layer can delegate the decision to a configurable handler (CLI prompt,
API callback, auto-deny for one-shot mode, etc.).
"""

from dataclasses import dataclass


@dataclass
class ApprovalRequest:
    tool_name: str
    command: str
    risk_level: str
    reason: str


class ApprovalRequired(Exception):
    """Raised by tools when an operation needs user approval before executing."""

    def __init__(self, request: ApprovalRequest):
        self.request = request
        super().__init__(f"[{request.risk_level}] {request.reason}: {request.command}")
