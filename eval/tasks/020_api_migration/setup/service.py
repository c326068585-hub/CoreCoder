"""User service layer."""

from formatters import format_user


def render_user(user_dict):
    return format_user(user_dict["name"], user_dict["email"])
