"""User domain model. Do not modify this file."""

from dataclasses import dataclass


@dataclass(frozen=True)
class User:
    name: str
    email: str
