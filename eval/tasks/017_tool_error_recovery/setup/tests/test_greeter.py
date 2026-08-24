from greeter import format_name, format_title


def test_format_name_capitalizes_first_letter_only():
    assert format_name("john smith") == "John smith"


def test_format_name_strips_whitespace():
    assert format_name("  alice  ") == "Alice"


def test_format_title_capitalizes_each_word():
    assert format_title("senior engineer") == "Senior Engineer"


def test_empty_inputs():
    assert format_name("") == ""
    assert format_title("") == ""
