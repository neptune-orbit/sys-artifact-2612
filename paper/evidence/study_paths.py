"""Resolve repository, archived RLE map, and fresh GPU output paths across environments."""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def artifact_root() -> Path:
    """Return the root directory of the artifact checkout."""
    requested = os.environ.get("PVLDB_ARTIFACT")
    if requested:
        return Path(requested).resolve()
    if (HERE.parent / "data/cesnet26_1h_466x4096.npz").is_file():
        return HERE.parent
    return HERE.parents[1]


def hourly_map() -> Path:
    """Return the path to the archived 65,536-gain hourly CESNET RLE map."""
    requested = os.environ.get("PVLDB_HOURLY_MAP")
    if requested:
        return Path(requested).resolve()
    return HERE.parent / "figure_source/hourly_bytes_rle.npz"


def run_directory() -> Path:
    """Create and return the output directory for fresh monitored GPU runs."""
    value = os.environ.get("PVLDB_RUN_DIR")
    path = Path(value).resolve() if value else artifact_root() / "build/paper/run"
    path.mkdir(parents=True, exist_ok=True)
    return path
