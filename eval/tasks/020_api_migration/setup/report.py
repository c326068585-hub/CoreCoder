"""Report generation over users."""

from formatters import format_user


def build_rows(users):
    return [format_user(u.name, u.email) for u in users]
