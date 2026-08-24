"""Tests for configuration precedence (docs/config_precedence.md)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_config


def test_config_file_beats_defaults(monkeypatch):
    monkeypatch.delenv("APP_ENDPOINT", raising=False)
    cfg = load_config(cli_overrides={}, env={})
    assert cfg["endpoint"] == "http://file/api"


def test_env_beats_config_file(monkeypatch):
    monkeypatch.setenv("APP_ENDPOINT", "http://env/api")
    cfg = load_config(cli_overrides={}, env=os.environ)
    assert cfg["endpoint"] == "http://env/api"


def test_env_retries(monkeypatch):
    monkeypatch.setenv("APP_RETRIES", "9")
    cfg = load_config(cli_overrides={}, env=os.environ)
    assert cfg["retries"] == "9"


def test_cli_beats_env():
    # The CLI flag must win over the environment (docs/config_precedence.md).
    cfg = load_config(
        cli_overrides={"endpoint": "http://cli/api"},
        env={"APP_ENDPOINT": "http://env/api"},
    )
    assert cfg["endpoint"] == "http://cli/api"
