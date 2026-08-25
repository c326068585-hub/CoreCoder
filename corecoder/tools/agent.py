"""Sub-agent spawning (inspired by Claude Code's AgentTool, 1397 lines).

The idea: for complex sub-tasks, spawn an independent agent with its own
conversation history and tool access. This lets the main agent delegate
work like "go research this codebase and report back" without polluting
its own context window.

Read-only sub-agents may run in parallel. Standard sub-agents remain exclusive
because they share the parent workspace.
"""

import copy
import uuid
from .base import (
    ConcurrencyMode,
    Tool,
    filesystem_resource,
    get_active_tool_call_id,
)
from ..approval import ApprovalRequest, ApprovalRequired
from .search_tools import SearchToolsTool


class AgentTool(Tool):
    name = "agent"
    description = (
        "Spawn a sub-agent to handle a complex sub-task independently. "
        "Use mode=read_only for independent analysis that can safely run in "
        "parallel. Use mode=isolated_write for parallel write tasks in a disposable "
        "workspace; it returns a patch without changing the main workspace. Use "
        "mode=standard only when changes must happen directly in the shared workspace. "
        "Use action=list_patches/apply_patch/discard_patch to manage returned patches."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "What the sub-agent should accomplish",
            },
            "mode": {
                "type": "string",
                "enum": ["read_only", "isolated_write", "standard"],
                "description": "Execution mode. Defaults to standard.",
            },
            "action": {
                "type": "string",
                "enum": ["run", "list_patches", "apply_patch", "discard_patch"],
                "description": "Run a sub-agent or manage a pending isolated patch.",
            },
            "patch_id": {
                "type": "string",
                "description": "Required for apply_patch and discard_patch.",
            },
        },
        "required": [],
    }

    # set by Agent.__init__ after construction
    _parent_agent = None

    def concurrency_mode_for(self, arguments: dict) -> ConcurrencyMode:
        action = arguments.get("action", "run")
        if action == "list_patches":
            return ConcurrencyMode.READ_ONLY
        if action in {"apply_patch", "discard_patch"}:
            return ConcurrencyMode.RESOURCE_WRITE
        if arguments.get("mode", "standard") == "read_only":
            return ConcurrencyMode.READ_ONLY
        if arguments.get("mode") == "isolated_write":
            return ConcurrencyMode.RESOURCE_WRITE
        return ConcurrencyMode.EXCLUSIVE

    def resources_read(self, arguments: dict):
        if arguments.get("action", "run") in {"list_patches", "apply_patch"}:
            return {filesystem_resource(str(self.context.workspace_root), recursive=True)}
        if arguments.get("mode", "standard") in {"read_only", "isolated_write"}:
            return {filesystem_resource(str(self.context.workspace_root), recursive=True)}
        return set()

    def resources_written(self, arguments: dict):
        if arguments.get("action") == "apply_patch":
            return {filesystem_resource(str(self.context.workspace_root), recursive=True)}
        return set()

    @staticmethod
    def _child_llm(parent_llm):
        """Share the provider client while isolating per-agent usage counters."""
        child_llm = copy.copy(parent_llm)
        child_llm.total_prompt_tokens = 0
        child_llm.total_completion_tokens = 0
        return child_llm

    def execute(
        self,
        task: str = "",
        mode: str = "standard",
        action: str = "run",
        patch_id: str | None = None,
        approved: bool = False,
    ) -> str:
        if action != "run":
            return self._manage_patch(action, patch_id, approved=approved)
        if mode not in {"read_only", "isolated_write", "standard"}:
            return f"Error: invalid agent mode '{mode}'"
        if self._parent_agent is None:
            return "Error: agent tool not initialized (no parent agent)"

        # import here to avoid circular dep
        from ..agent import Agent

        parent = self._parent_agent
        if mode == "read_only":
            child_tools = [
                tool for tool in parent.tools
                if tool.name != "agent"
                and not isinstance(tool, SearchToolsTool)
                and tool.concurrency_mode == ConcurrencyMode.READ_ONLY
            ]
            child_task = (
                "[Read-only sub-agent] Analyze and report findings. "
                "Do not modify files, run commands, or perform external side effects.\n\n"
                + task
            )
            child_context = parent.tool_context.child(share_changes=False)
        elif mode == "standard":
            child_tools = [
                tool for tool in parent.tools
                if tool.name != "agent" and not isinstance(tool, SearchToolsTool)
            ]
            child_task = task
            child_context = parent.tool_context.child(share_changes=True)

        if mode == "isolated_write":
            return self._execute_isolated(parent, task)

        sub = Agent(
            llm=self._child_llm(parent.llm),
            tools=child_tools,
            max_context_tokens=parent.context.max_tokens,
            max_rounds=20,
            tool_context=child_context,
            # Trace propagation: the sub-agent writes into the parent's
            # recorder (same trace_id) under its own auto-generated agent_id.
            trace=parent.trace,
            parent_agent_id=parent.agent_id,
            parent_tool_call_id=get_active_tool_call_id(),
            tool_disclosure=parent.tool_disclosure_mode,
            mcp_top_k=parent.mcp_top_k,
            mcp_disclosure_budget_ratio=parent.mcp_disclosure_budget_ratio,
            mcp_working_set_max=parent.mcp_working_set_max,
        )

        try:
            result = sub.chat(child_task)
            return f"[Sub-agent completed: {mode}]\n{result}"
        except Exception as e:
            return f"Sub-agent error: {e}"

    def _manage_patch(
        self,
        action: str,
        patch_id: str | None,
        *,
        approved: bool = False,
    ) -> str:
        parent = self._parent_agent
        if parent is None:
            return "Error: agent tool not initialized (no parent agent)"
        if action == "list_patches":
            with parent._agent_patches_lock:
                ids = sorted(parent._agent_patches)
            return "Pending patches:\n" + "\n".join(ids) if ids else "No pending patches."
        if action not in {"apply_patch", "discard_patch"}:
            return f"Error: invalid agent action '{action}'"
        if not patch_id:
            return f"Error: patch_id is required for {action}"
        with parent._agent_patches_lock:
            changeset = parent._agent_patches.get(patch_id)
            if changeset is None:
                return f"Error: unknown patch_id '{patch_id}'"
            if action == "discard_patch":
                del parent._agent_patches[patch_id]
                return f"Discarded patch {patch_id}"
            if not approved:
                files = ", ".join(
                    change.relative_path for change in changeset.changes[:5]
                )
                if len(changeset.changes) > 5:
                    files += f", ... (+{len(changeset.changes) - 5})"
                raise ApprovalRequired(ApprovalRequest(
                    tool_name="agent",
                    command=f"apply patch {patch_id} ({files or 'no file changes'})",
                    risk_level="medium",
                    reason=(
                        f"apply {len(changeset.changes)} isolated sub-agent file "
                        f"change(s) to {parent.tool_context.workspace_root}"
                    ),
                ))
            applied, message = changeset.apply(parent.tool_context.workspace_root)
            if applied:
                for change in changeset.changes:
                    parent.tool_context.changed_files.add(str(
                        (parent.tool_context.workspace_root / change.relative_path).resolve()
                    ))
                del parent._agent_patches[patch_id]
                return f"{message}: {patch_id}"
            return message

    def _execute_isolated(self, parent, task: str) -> str:
        from ..agent import Agent
        from .context import ToolContext
        from .workspace import IsolatedWorkspace

        try:
            with IsolatedWorkspace(parent.tool_context.workspace_root) as workspace:
                relative_cwd = parent.tool_context.cwd.relative_to(
                    parent.tool_context.workspace_root
                )
                isolated_cwd = workspace.root / relative_cwd
                child_context = ToolContext(
                    workspace_root=workspace.root,
                    cwd=isolated_cwd,
                    restrict_to_workspace=True,
                )
                child_tools = [
                    tool for tool in parent.tools
                    if tool.name != "agent" and not isinstance(tool, SearchToolsTool)
                ]
                sub = Agent(
                    llm=self._child_llm(parent.llm),
                    tools=child_tools,
                    max_context_tokens=parent.context.max_tokens,
                    max_rounds=20,
                    tool_context=child_context,
                    # Trace propagation: same recorder / trace_id as the parent,
                    # own agent_id, linked via the triggering tool_call_id.
                    trace=parent.trace,
                    parent_agent_id=parent.agent_id,
                    parent_tool_call_id=get_active_tool_call_id(),
                    tool_disclosure=parent.tool_disclosure_mode,
                    mcp_top_k=parent.mcp_top_k,
                    mcp_disclosure_budget_ratio=parent.mcp_disclosure_budget_ratio,
                    mcp_working_set_max=parent.mcp_working_set_max,
                )
                result = sub.chat(
                    "[Isolated write sub-agent] Work only inside the disposable "
                    "workspace. Make and verify the requested changes. The main "
                    "workspace will not be modified directly.\n\n" + task
                )
                patch = workspace.patch()
                changeset = workspace.changeset()
                patch_id = uuid.uuid4().hex[:12]
                with parent._agent_patches_lock:
                    parent._agent_patches[patch_id] = changeset
            return (
                f"[Sub-agent completed: isolated_write]\n{result}\n\n"
                f"[Pending patch: {patch_id}]\n{patch}\n"
                f"Apply with agent(action='apply_patch', patch_id='{patch_id}')."
            )
        except Exception as e:
            return f"Sub-agent error: {e}"
