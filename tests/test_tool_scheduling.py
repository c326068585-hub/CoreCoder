"""Tests for safe tool-call scheduling."""

import threading
import time

from corecoder.agent import Agent
from corecoder.llm import ToolCall
from corecoder.tools.base import ConcurrencyMode, Tool


class RecordingTool(Tool):
    description = "Test tool"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, name, mode, events, delay=0.0):
        self.name = name
        self.concurrency_mode = mode
        self.events = events
        self.delay = delay

    def execute(self, **kwargs):
        self.events.append(("start", self.name, time.monotonic(), threading.get_ident()))
        time.sleep(self.delay)
        self.events.append(("end", self.name, time.monotonic(), threading.get_ident()))
        return self.name


class FailingTool(RecordingTool):
    def execute(self, **kwargs):
        raise RuntimeError("test failure")


def make_agent(tools):
    return Agent(
        llm=object(),
        tools=tools,
    )


def call(index, name):
    return ToolCall(id=f"call-{index}", name=name, arguments={})


def test_consecutive_read_only_tools_run_in_parallel():
    events = []
    tools = [
        RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events, 0.08),
        RecordingTool("read-b", ConcurrencyMode.READ_ONLY, events, 0.08),
    ]

    results = make_agent(tools)._exec_tools_safely([
        call(0, "read-a"),
        call(1, "read-b"),
    ])

    starts = {name: timestamp for event, name, timestamp, _ in events if event == "start"}
    ends = {name: timestamp for event, name, timestamp, _ in events if event == "end"}
    assert results == ["read-a", "read-b"]
    assert starts["read-a"] < ends["read-b"]
    assert starts["read-b"] < ends["read-a"]


def test_exclusive_tool_is_a_serial_barrier():
    events = []
    tools = [
        RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events, 0.02),
        RecordingTool("write", ConcurrencyMode.EXCLUSIVE, events, 0.02),
        RecordingTool("read-b", ConcurrencyMode.READ_ONLY, events, 0.02),
    ]

    results = make_agent(tools)._exec_tools_safely([
        call(0, "read-a"),
        call(1, "write"),
        call(2, "read-b"),
    ])

    times = {(event, name): timestamp for event, name, timestamp, _ in events}
    assert results == ["read-a", "write", "read-b"]
    assert times[("end", "read-a")] <= times[("start", "write")]
    assert times[("end", "write")] <= times[("start", "read-b")]


def test_multiple_exclusive_tools_keep_strict_order():
    events = []
    tools = [
        RecordingTool("write-a", ConcurrencyMode.EXCLUSIVE, events, 0.02),
        RecordingTool("write-b", ConcurrencyMode.EXCLUSIVE, events, 0.01),
    ]

    results = make_agent(tools)._exec_tools_safely([
        call(0, "write-a"),
        call(1, "write-b"),
    ])

    times = {(event, name): timestamp for event, name, timestamp, _ in events}
    assert results == ["write-a", "write-b"]
    assert times[("end", "write-a")] <= times[("start", "write-b")]


def test_parallel_results_keep_model_call_order():
    events = []
    tools = [
        RecordingTool("slow", ConcurrencyMode.READ_ONLY, events, 0.06),
        RecordingTool("fast", ConcurrencyMode.READ_ONLY, events, 0.01),
    ]

    results = make_agent(tools)._exec_tools_safely([
        call(0, "slow"),
        call(1, "fast"),
    ])

    assert results == ["slow", "fast"]


def test_unknown_tool_is_an_exclusive_barrier():
    events = []
    read = RecordingTool("read", ConcurrencyMode.READ_ONLY, events, 0.01)
    agent = make_agent([read])

    batches = agent._build_execution_batches([
        call(0, "read"),
        call(1, "unknown"),
        call(2, "read"),
    ])

    assert [
        (batch.parallel, [item.index for item in batch.calls])
        for batch in batches
    ] == [
        (True, [0]),
        (False, [1]),
        (True, [2]),
    ]


def test_batch_callback_reports_effective_parallelism():
    events = []
    batches = []
    tools = [
        RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events),
        RecordingTool("read-b", ConcurrencyMode.READ_ONLY, events),
        RecordingTool("write", ConcurrencyMode.EXCLUSIVE, events),
        RecordingTool("read-c", ConcurrencyMode.READ_ONLY, events),
    ]

    make_agent(tools)._exec_tools_safely(
        [
            call(0, "read-a"),
            call(1, "read-b"),
            call(2, "write"),
            call(3, "read-c"),
        ],
        on_batch=lambda parallel, calls: batches.append(
            (parallel, [tool_call.name for tool_call in calls])
        ),
    )

    assert batches == [
        (True, ["read-a", "read-b"]),
        (False, ["write"]),
        (False, ["read-c"]),
    ]


def test_builtin_tool_concurrency_defaults():
    from corecoder.tools import get_tool

    for name in ("read_file", "glob", "grep"):
        assert get_tool(name).concurrency_mode == ConcurrencyMode.READ_ONLY

    for name in ("write_file", "edit_file"):
        assert get_tool(name).concurrency_mode == ConcurrencyMode.RESOURCE_WRITE

    for name in ("bash", "agent"):
        assert get_tool(name).concurrency_mode == ConcurrencyMode.EXCLUSIVE


def test_resource_conflicts_for_same_file(tmp_path):
    from corecoder.tools import get_tool

    path = str(tmp_path / "shared.py")
    agent = make_agent([
        get_tool("read_file"),
        get_tool("edit_file"),
        get_tool("write_file"),
    ])
    read = ToolCall("read", "read_file", {"file_path": path})
    edit = ToolCall("edit", "edit_file", {
        "file_path": path,
        "old_string": "a",
        "new_string": "b",
    })
    write = ToolCall("write", "write_file", {"file_path": path, "content": "x"})

    assert agent._calls_conflict(read, edit)
    assert agent._calls_conflict(edit, write)


def test_independent_file_resources_do_not_conflict(tmp_path):
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("read_file"), get_tool("write_file")])
    read = ToolCall("read", "read_file", {"file_path": str(tmp_path / "a.py")})
    write = ToolCall("write", "write_file", {
        "file_path": str(tmp_path / "b.py"),
        "content": "x",
    })

    assert not agent._calls_conflict(read, write)


def test_recursive_directory_read_conflicts_with_nested_write(tmp_path):
    from corecoder.tools import get_tool

    src = tmp_path / "src"
    src.mkdir()
    agent = make_agent([get_tool("grep"), get_tool("write_file")])
    grep = ToolCall("grep", "grep", {"pattern": "x", "path": str(src)})
    write = ToolCall("write", "write_file", {
        "file_path": str(src / "nested.py"),
        "content": "x",
    })

    assert agent._calls_conflict(grep, write)


def test_unknown_and_exclusive_tools_always_conflict():
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("read_file"), get_tool("bash")])
    read = ToolCall("read", "read_file", {"file_path": "a.py"})
    bash = ToolCall("bash", "bash", {"command": "echo ok"})
    unknown = ToolCall("unknown", "missing", {})

    assert agent._calls_conflict(read, bash)
    assert agent._calls_conflict(read, unknown)


def test_invalid_resource_arguments_fall_back_to_conflict():
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("read_file")])
    valid = ToolCall("valid", "read_file", {"file_path": "a.py"})
    missing_path = ToolCall("invalid", "read_file", {})

    assert agent._calls_conflict(valid, missing_path)

    batches = agent._build_execution_batches([valid, missing_path])
    assert [len(batch.calls) for batch in batches] == [1, 1]


def test_independent_writes_parallelize_by_default(tmp_path):
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("write_file")])
    calls = [
        ToolCall("a", "write_file", {
            "file_path": str(tmp_path / "a.txt"), "content": "a"
        }),
        ToolCall("b", "write_file", {
            "file_path": str(tmp_path / "b.txt"), "content": "b"
        }),
    ]

    batches = agent._build_execution_batches(calls)

    assert [(batch.parallel, len(batch.calls)) for batch in batches] == [(True, 2)]


def test_resource_writes_execute_concurrently():
    events = []
    tools = [
        RecordingTool("write-a", ConcurrencyMode.RESOURCE_WRITE, events, 0.08),
        RecordingTool("write-b", ConcurrencyMode.RESOURCE_WRITE, events, 0.08),
    ]
    agent = make_agent(tools)

    results = agent._exec_tools_safely([
        call(0, "write-a"),
        call(1, "write-b"),
    ])

    starts = {name: timestamp for event, name, timestamp, _ in events if event == "start"}
    ends = {name: timestamp for event, name, timestamp, _ in events if event == "end"}
    assert results == ["write-a", "write-b"]
    assert starts["write-a"] < ends["write-b"]
    assert starts["write-b"] < ends["write-a"]


def test_scheduler_stats_record_parallel_and_serial_batches():
    events = []
    tools = [
        RecordingTool("read-a", ConcurrencyMode.READ_ONLY, events),
        RecordingTool("read-b", ConcurrencyMode.READ_ONLY, events),
        RecordingTool("write", ConcurrencyMode.EXCLUSIVE, events),
    ]
    agent = make_agent(tools)

    agent._exec_tools_safely([
        call(0, "read-a"),
        call(1, "read-b"),
        call(2, "write"),
    ])
    stats = agent.scheduler_stats()

    assert stats["parallel_batches"] == 1
    assert stats["serial_batches"] == 1
    assert stats["tool_calls"] == 3
    assert stats["parallel_tool_calls"] == 2
    assert stats["execution_seconds"] >= 0
    assert stats["parallel_serial_seconds"] >= 0
    assert stats["parallel_wall_seconds"] >= 0
    assert stats["estimated_seconds_saved"] >= 0
    assert stats["parallel_time_reduction_percent"] >= 0


def test_scheduler_stats_estimate_parallel_time_saved():
    events = []
    tools = [
        RecordingTool("slow-a", ConcurrencyMode.READ_ONLY, events, 0.08),
        RecordingTool("slow-b", ConcurrencyMode.READ_ONLY, events, 0.08),
    ]
    agent = make_agent(tools)

    agent._exec_tools_safely([
        call(0, "slow-a"),
        call(1, "slow-b"),
    ])
    stats = agent.scheduler_stats()

    assert stats["parallel_serial_seconds"] > stats["parallel_wall_seconds"]
    assert stats["estimated_seconds_saved"] > 0
    assert 0 < stats["parallel_time_reduction_percent"] < 100


def test_scheduler_stats_count_conflict_barriers(tmp_path):
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("read_file"), get_tool("write_file")])
    path = str(tmp_path / "same.txt")

    agent._exec_tools_safely([
        ToolCall("read", "read_file", {"file_path": path}),
        ToolCall("write", "write_file", {"file_path": path, "content": "x"}),
    ])

    assert agent.scheduler_stats()["conflict_barriers"] == 1


def test_reset_clears_scheduler_stats():
    events = []
    tool = RecordingTool("read", ConcurrencyMode.READ_ONLY, events)
    agent = make_agent([tool])
    agent._exec_tools_safely([call(0, "read")])

    agent.reset()

    assert agent.scheduler_stats()["tool_calls"] == 0
    assert agent.scheduler_stats()["tools"] == {}


def test_scheduler_stats_track_each_tool():
    events = []
    tools = [
        RecordingTool("read", ConcurrencyMode.READ_ONLY, events, 0.01),
        FailingTool("broken", ConcurrencyMode.EXCLUSIVE, events),
    ]
    agent = make_agent(tools)

    results = agent._exec_tools_safely([
        call(0, "read"),
        call(1, "broken"),
        call(2, "read"),
    ])
    stats = agent.scheduler_stats()["tools"]

    assert results[0] == "read"
    assert results[1].startswith("Error executing broken:")
    assert stats["read"]["calls"] == 2
    assert stats["read"]["failures"] == 0
    assert stats["read"]["execution_seconds"] > 0
    assert stats["broken"]["calls"] == 1
    assert stats["broken"]["failures"] == 1


def test_unknown_tool_is_counted_as_failure():
    agent = make_agent([])

    result = agent._exec_tools_safely([call(0, "unknown")])

    stats = agent.scheduler_stats()["tools"]["unknown"]
    assert result == ["Error: unknown tool 'unknown'"]
    assert stats["calls"] == 1
    assert stats["failures"] == 1


def test_conflicting_writes_remain_separate(tmp_path):
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("write_file")])
    path = str(tmp_path / "same.txt")
    calls = [
        ToolCall("a", "write_file", {"file_path": path, "content": "a"}),
        ToolCall("b", "write_file", {"file_path": path, "content": "b"}),
    ]

    batches = agent._build_execution_batches(calls)

    assert [len(batch.calls) for batch in batches] == [1, 1]


def test_non_conflicting_read_and_write_parallelize_by_default(tmp_path):
    from corecoder.tools import get_tool

    agent = make_agent([get_tool("read_file"), get_tool("write_file")])
    calls = [
        ToolCall("read", "read_file", {"file_path": str(tmp_path / "a.txt")}),
        ToolCall("write", "write_file", {
            "file_path": str(tmp_path / "b.txt"), "content": "b"
        }),
    ]

    batches = agent._build_execution_batches(calls)

    assert [(batch.parallel, len(batch.calls)) for batch in batches] == [(True, 2)]
