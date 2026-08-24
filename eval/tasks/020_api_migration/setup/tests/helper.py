"""Test helpers."""

from formatters import format_user


def user_line(user):
    return format_user(user.name, user.email)
