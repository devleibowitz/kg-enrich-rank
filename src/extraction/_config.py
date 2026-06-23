"""Shared config helpers for extraction stage scripts."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.kg.schema import PROJECT_ROOT

EXTRACTION_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path | None = None) -> tuple[dict, Path]:
    """Load config.yaml; data paths resolve against the repository root."""
    config_file = config_path or (EXTRACTION_DIR / "config.yaml")
    with open(config_file, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg, PROJECT_ROOT


def resolve_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve a config path relative to the repository root."""
    return (base_dir / relative_path).resolve()
