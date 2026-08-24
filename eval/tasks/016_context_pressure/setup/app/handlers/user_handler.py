"""User handler: user-facing helpers that read the effective config."""

import re

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_user(raw: dict, cfg: dict) -> dict | None:
    """Validate and normalize a user dict; None when invalid."""
    name = str(raw.get("name", "")).strip()
    email = str(raw.get("email", "")).strip()
    if not name or not _EMAIL_RE.match(email):
        return None
    return {
        "name": name,
        "email": email.lower(),
        "region": cfg.get("region", "global"),
    }


def list_active(users, max_items: int = 50):
    """Return the first max_items users with active=True."""
    active = [u for u in users if u.get("active")]
    return active[:max_items]
