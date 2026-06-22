"""Unified configuration loading for FGTR.

Non-secret settings live in a YAML file (``configs/default.yaml``); secrets
(API keys, base URLs) come only from the environment / a ``.env`` file and are
never stored in the config or the repo.

Usage
-----
>>> from fgtr.config import load_config
>>> cfg = load_config()                  # loads configs/default.yaml + .env
>>> cfg["llm"]["chat_model"]
'gpt-4o-mini'
>>> cfg.openai_api_key                    # from env, raises if missing
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

try:  # optional: load a local .env if python-dotenv is installed
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

# Repo root = the FGTR/ directory (parent of this file's package).
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


class Config(dict):
    """A plain dict of YAML settings, plus typed access to env-only secrets."""

    # ---- secrets (environment only) ----
    @property
    def openai_api_key(self) -> str:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        return key

    @property
    def openai_base_url(self) -> Optional[str]:
        return os.getenv("OPENAI_BASE_URL") or None

    # ---- path helpers (resolve relative paths against the repo root) ----
    def resolve(self, path: str | os.PathLike) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load YAML config and the local ``.env``.

    Resolution order for the config path: explicit ``path`` arg >
    ``$FGTR_CONFIG`` env var > ``configs/default.yaml``.
    """
    if load_dotenv is not None:
        load_dotenv(REPO_ROOT / ".env")

    cfg_path = Path(path or os.getenv("FGTR_CONFIG") or DEFAULT_CONFIG_PATH)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f) or {}
    return Config(data)
