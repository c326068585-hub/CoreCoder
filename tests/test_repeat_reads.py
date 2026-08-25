"""Tests for repeated file-read telemetry in summarize_trace()."""

import tempfile

import pytest

from corecoder.trace import TraceRecorder, summarize_trace


def _write_read_trace(path, reads, agent="main"):
    rec = TraceRecorder(path)
    rec.record("agent_start", agent_id="main", metadata={"input_len": 1})
    for i, fp in enumerate(reads):
        rec.record("tool_start", round=i + 1, tool_call_id=f"c{i}",
                   tool_name="read_file", tool_args_hash="sha256:x",
                   agent_id=agent, metadata={"safe_args": {"file_path": fp}})
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()


def test_repeat_read_metrics():
    path = tempfile.mkdtemp() + "/t.jsonl"
    _write_read_trace(path, ["foo.py", "foo.py", "bar.py"])
    s = summarize_trace(path)
    assert s["read_file_calls"] == 3
    assert s["unique_files_read"] == 2
    assert s["repeat_file_reads"] == 1
    assert s["repeat_read_ratio"] == pytest.approx(1 / 3, abs=1e-4)


def test_relative_paths_normalized():
    path = tempfile.mkdtemp() + "/t.jsonl"
    _write_read_trace(path, ["foo.py", "./foo.py", "a/../foo.py"])
    s = summarize_trace(path)
    assert s["read_file_calls"] == 3
    assert s["unique_files_read"] == 1
    assert s["repeat_file_reads"] == 2
    assert s["repeat_read_ratio"] == pytest.approx(2 / 3, abs=1e-4)


def test_zero_reads_ratio_is_none():
    path = tempfile.mkdtemp() + "/t.jsonl"
    _write_read_trace(path, [])
    s = summarize_trace(path)
    assert s["read_file_calls"] == 0
    assert s["unique_files_read"] == 0
    assert s["repeat_file_reads"] == 0
    assert s["repeat_read_ratio"] is None  # undefined, never faked as 0


def test_subagent_reads_included_in_total():
    path = tempfile.mkdtemp() + "/t.jsonl"
    rec = TraceRecorder(path)
    rec.record("agent_start", agent_id="main", metadata={"input_len": 1})
    rec.record("tool_start", round=1, tool_call_id="c1", tool_name="read_file",
               agent_id="main", metadata={"safe_args": {"file_path": "main.py"}})
    rec.record("tool_start", round=1, tool_call_id="c2", tool_name="read_file",
               agent_id="sub_abc123", parent_agent_id="main",
               metadata={"safe_args": {"file_path": "sub.py"}})
    rec.record("tool_start", round=1, tool_call_id="c3", tool_name="read_file",
               agent_id="sub_abc123", parent_agent_id="main",
               metadata={"safe_args": {"file_path": "main.py"}})
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()
    s = summarize_trace(path)
    assert s["read_file_calls"] == 3  # main + sub-agent reads
    assert s["unique_files_read"] == 2
    assert s["repeat_file_reads"] == 1


def test_no_machine_paths_in_output():
    """Read metrics are counts only; normalized paths never leak into reports."""
    path = tempfile.mkdtemp() + "/t.jsonl"
    rec = TraceRecorder(path)
    rec.record("agent_start", agent_id="main", metadata={"input_len": 1})
    rec.record("tool_start", round=1, tool_call_id="c1", tool_name="read_file",
               agent_id="main",
               metadata={"safe_args": {"file_path": "C:/Users/someone/secret.py"}})
    rec.record("agent_end", agent_id="main", status="ok")
    rec.close()
    s = summarize_trace(path)
    assert s["read_file_calls"] == 1
    assert s["unique_files_read"] == 1
    # the path itself never appears in any summary field
    text = str(s)
    assert "C:/Users/someone" not in text
