from pathlib import Path

import pytest

from corecoder.agent import Agent
from corecoder.tools.bash import BashTool
from corecoder.tools.context import ToolContext
from corecoder.tools.edit import EditFileTool
from corecoder.tools.read import ReadFileTool


class DummyLLM:
    total_prompt_tokens = 0
    total_completion_tokens = 0


def test_relative_paths_are_resolved_per_agent(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "same.txt").write_text("left")
    (right / "same.txt").write_text("right")

    left_agent = Agent(DummyLLM(), [ReadFileTool()], tool_context=ToolContext(left))
    right_agent = Agent(DummyLLM(), [ReadFileTool()], tool_context=ToolContext(right))

    assert "left" in left_agent.tools[0].execute("same.txt")
    assert "right" in right_agent.tools[0].execute("same.txt")


def test_bash_cwd_is_isolated_between_agents(tmp_path):
    child = tmp_path / "child"
    child.mkdir()
    first = ToolContext(tmp_path)
    second = ToolContext(tmp_path)
    first_bash = BashTool().with_context(first)
    second_bash = BashTool().with_context(second)

    assert "Error" not in first_bash.execute("cd child")
    assert first.cwd == child.resolve()
    assert second.cwd == tmp_path.resolve()
    assert second_bash.context.cwd == tmp_path.resolve()


def test_changed_files_are_tracked_per_context(tmp_path):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    (first_root / "value.txt").write_text("old")
    (second_root / "value.txt").write_text("old")
    first = ToolContext(first_root)
    second = ToolContext(second_root)

    EditFileTool().with_context(first).execute("value.txt", "old", "new")

    assert str((first_root / "value.txt").resolve()) in first.changed_files
    assert not second.changed_files


def test_restricted_context_rejects_workspace_escape(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    context = ToolContext(workspace, restrict_to_workspace=True)

    with pytest.raises(ValueError, match="escapes workspace"):
        context.resolve_path("../outside.txt")


def test_prompt_uses_agent_context_cwd(tmp_path):
    agent = Agent(DummyLLM(), [ReadFileTool()], tool_context=ToolContext(tmp_path))
    assert f"Working directory: {tmp_path.resolve()}" in agent._system
