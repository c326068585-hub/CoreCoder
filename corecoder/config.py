"""Configuration - env vars and defaults."""

import os
from dataclasses import dataclass
from pathlib import Path

def _load_dotenv():
    """Load .env from cwd, walking up to home dir. No-op if python-dotenv missing."""
    try:
        from dotenv import load_dotenv
        # search cwd first, then parent dirs up to ~
        env_path = Path(".env")
        if not env_path.exists():
            cur = Path.cwd()
            home = Path.home()
            while cur != home and cur != cur.parent:
                candidate = cur / ".env"
                if candidate.exists():
                    env_path = candidate
                    break
                cur = cur.parent
        load_dotenv(env_path, override=False)
    except ImportError:
        pass  # python-dotenv not installed, silently skip


@dataclass
class Config:
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.0
    max_context_tokens: int = 128_000
    provider: str = "openai"
    # Deterministic reasoning mode: None -> provider default (not sent to the
    # API); "enabled"/"disabled" -> sent explicitly. Set via
    # CORECODER_THINKING_MODE.
    thinking_mode: str | None = None
    # Reasoning effort for thinking mode: None -> provider default;
    # "high"/"max" -> sent explicitly (only when thinking is enabled).
    # Set via CORECODER_REASONING_EFFORT.
    reasoning_effort: str | None = None
    # Structured Task Memory: off by default. Enabled when
    # CORECODER_STRUCTURED_MEMORY is "1"/"true".
    structured_memory: bool = False

    @classmethod
    def from_env(cls) -> "Config":
        # load .env if present (won't override existing env vars)
        _load_dotenv()
        # pick up common env vars automatically
        api_key = (
            os.getenv("CORECODER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or ""
        )
        thinking = os.getenv("CORECODER_THINKING_MODE")
        if thinking not in (None, "enabled", "disabled"):
            thinking = None
        effort = os.getenv("CORECODER_REASONING_EFFORT")
        if effort not in (None, "high", "max"):
            effort = None
        mem_raw = os.getenv("CORECODER_STRUCTURED_MEMORY", "").strip().lower()
        structured_memory = mem_raw in ("1", "true", "yes", "on")
        return cls(
            model=os.getenv("CORECODER_MODEL", "gpt-4o"),
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("CORECODER_BASE_URL"),
            max_tokens=int(os.getenv("CORECODER_MAX_TOKENS", "4096")),
            temperature=float(os.getenv("CORECODER_TEMPERATURE", "0")),
            max_context_tokens=int(os.getenv("CORECODER_MAX_CONTEXT", "128000")),
            provider=os.getenv("CORECODER_PROVIDER", "openai"),
            thinking_mode=thinking,
            reasoning_effort=effort,
            structured_memory=structured_memory,
        )
