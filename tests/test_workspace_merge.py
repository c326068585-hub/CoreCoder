from corecoder.tools.workspace import FileChange, WorkspaceChangeSet


def test_three_way_merges_non_overlapping_line_changes(tmp_path):
    target = tmp_path / "value.txt"
    base = b"first\nmiddle\nlast\n"
    target.write_bytes(b"FIRST\nmiddle\nlast\n")
    changes = WorkspaceChangeSet((
        FileChange("value.txt", base, b"first\nmiddle\nLAST\n"),
    ))

    applied, message = changes.apply(tmp_path)

    assert applied is True
    assert "three-way merged 1" in message
    assert target.read_bytes() == b"FIRST\nmiddle\nLAST\n"


def test_three_way_rejects_overlapping_line_changes(tmp_path):
    target = tmp_path / "value.txt"
    base = b"first\nmiddle\nlast\n"
    target.write_bytes(b"first\nCURRENT\nlast\n")
    changes = WorkspaceChangeSet((
        FileChange("value.txt", base, b"first\nINCOMING\nlast\n"),
    ))

    applied, message = changes.apply(tmp_path)

    assert applied is False
    assert "Patch conflict" in message
    assert target.read_bytes() == b"first\nCURRENT\nlast\n"


def test_conflict_prevents_partial_multi_file_application(tmp_path):
    clean = tmp_path / "clean.txt"
    conflict = tmp_path / "conflict.txt"
    clean.write_text("base\n")
    conflict.write_text("current\n")
    changes = WorkspaceChangeSet((
        FileChange("clean.txt", b"base\n", b"incoming\n"),
        FileChange("conflict.txt", b"base\n", b"incoming\n"),
    ))

    applied, _ = changes.apply(tmp_path)

    assert applied is False
    assert clean.read_text() == "base\n"
    assert conflict.read_text() == "current\n"


def test_binary_divergence_is_not_auto_merged(tmp_path):
    target = tmp_path / "asset.bin"
    target.write_bytes(b"\x00current")
    changes = WorkspaceChangeSet((
        FileChange("asset.bin", b"\x00base", b"\x00incoming"),
    ))

    applied, _ = changes.apply(tmp_path)

    assert applied is False
    assert target.read_bytes() == b"\x00current"
