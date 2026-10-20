"""Paths and environment-driven settings."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = APP_ROOT / "fixtures"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_dotenv(path: Path = APP_ROOT / ".env") -> None:
    """Minimal .env support: KEY=VALUE lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


load_dotenv()

PROVIDERS = ("anthropic", "openai", "offline")

# Defaults can be overridden with LLM_MODEL.
DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-6-astra",
    "offline": "rules",
}

API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def data_dir() -> Path:
    """Where the mock outbox, handoff records and trace logs are written."""
    return Path(os.environ.get("SOP_DATA_DIR") or APP_ROOT / "var")


def today() -> date:
    """The current date. SOP_TODAY (YYYY-MM-DD) pins it for tests and demos."""
    pinned = os.environ.get("SOP_TODAY")
    if pinned:
        return date.fromisoformat(pinned)
    return date.today()


def default_provider() -> str:
    configured = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if configured in PROVIDERS:
        return configured
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "anthropic"


def default_model(provider: str) -> str:
    configured = os.environ.get("LLM_MODEL", "").strip()
    if configured and provider == default_provider():
        return configured
    return DEFAULT_MODELS[provider]


def env_api_key(provider: str) -> str | None:
    name = API_KEY_ENV.get(provider)
    return os.environ.get(name) if name else None
