from formatters import format_user


def test_format_user():
    assert format_user("Alice", "a@x.com") == "Alice <a@x.com>"
