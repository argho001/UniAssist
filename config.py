from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml and .env secrets."""
    load_dotenv(ROOT_DIR / ".env")
    path = Path(config_path) if config_path else ROOT_DIR / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Allow env var overrides for deployment flexibility
    if os.getenv("MODEL_DIR"):
        cfg.setdefault("classifier", {})["model_dir"] = os.getenv("MODEL_DIR")
    if os.getenv("INDEX_DIR"):
        cfg.setdefault("retrieval", {})["index_dir"] = os.getenv("INDEX_DIR")
    if os.getenv("GROQ_MODEL"):
        cfg.setdefault("llm", {}).setdefault("groq", {})["model"] = os.getenv("GROQ_MODEL")
    if os.getenv("PORT"):
        cfg.setdefault("api", {})["port"] = int(os.getenv("PORT"))
    return cfg


def resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else ROOT_DIR / p
