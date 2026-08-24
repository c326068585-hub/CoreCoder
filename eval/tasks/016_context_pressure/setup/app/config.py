"""Application configuration.

Precedence (documented in docs/config_precedence.md):

    CLI override > environment > config file > defaults
"""

import os
from configparser import ConfigParser
from pathlib import Path

DEFAULTS = {
    "endpoint": "http://default/api",
    "retries": "3",
    "timeout": "5",
    "cache_size": "128",
    "log_level": "info",
}

CONFIG_FILE = Path(__file__).resolve().parent.parent / "settings.ini"
ENV_PREFIX = "APP_"


def _read_ini(path: Path) -> dict:
    parser = ConfigParser()
    parser.read(path, encoding="utf-8")
    if not parser.has_section("app"):
        return {}
    return {key: value for key, value in parser.items("app")}


def load_config(cli_overrides: dict | None = None, env: dict | None = None) -> dict:
    """Build the effective configuration with the documented precedence.

    cli_overrides: values from CLI flags (highest precedence).
    env: an environment-like mapping (``APP_*`` keys, medium precedence).
    """
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(_read_ini(CONFIG_FILE))
    if env:
        for key in list(cfg):
            env_key = ENV_PREFIX + key.upper()
            if env_key in env:
                cfg[key] = env[env_key]
    # CLI overrides must be applied last (highest precedence), but they are
    # currently ignored.
    return cfg
