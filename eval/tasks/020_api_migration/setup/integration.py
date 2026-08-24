"""Integration adapter: consumes raw user dicts from an external system."""

from formatters import format_user


def extract_lines(raw_users):
    return [format_user(d["name"], d["email"]) for d in raw_users]
