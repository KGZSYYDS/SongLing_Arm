"""Canonical path discovery helpers for SongLing_Arm (layout-independent)."""

from __future__ import annotations

import sys
from pathlib import Path


def find_repo_root(start: str | Path | None = None) -> Path:
    """Resolve the SongLing_Arm repository root regardless of file nesting depth."""
    cur = Path(start or __file__).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "piperx_toolkit").is_dir() and (
            (candidate / "piper_sdk").is_dir() or (candidate / "policies").is_dir()
        ):
            return candidate
    # Fallback when called from standard top-level piperx_toolkit/runtime/paths.py
    return Path(__file__).resolve().parents[2]


def openpi_client_src(repo_root: Path | None = None) -> Path:
    """Return the canonical openpi-client src directory (with legacy vla/ fallback)."""
    root = repo_root or find_repo_root()
    canonical = root / "policies" / "openpi" / "packages" / "openpi-client" / "src"
    if canonical.is_dir():
        return canonical
    return root / "vla" / "packages" / "openpi-client" / "src"


def default_env_config(repo_root: Path | None = None, name: str = "dual_piperx.yaml") -> Path:
    """Return the canonical deploy config file (with legacy data-collecting/ fallback)."""
    root = repo_root or find_repo_root()
    canonical = root / "deploy" / "configs" / name
    if canonical.is_file():
        return canonical
    return root / "data-collecting" / "configs" / name


def resolve_legacy_config_path(path: str | Path) -> Path:
    """Transparently redirect ONLY explicit legacy `data-collecting/configs/<name>` paths to `deploy/configs/<name>`."""
    p = Path(path)
    if p.exists():
        return p
    parts = p.parts
    for idx in range(len(parts) - 2):
        if parts[idx] == "data-collecting" and parts[idx + 1] == "configs":
            candidate = Path(*parts[:idx], "deploy", "configs", *parts[idx + 2 :])
            if candidate.exists():
                return candidate
    return p


def piper_sdk_root(repo_root: Path | None = None) -> Path | None:
    """Resolve the unified AgileX `piper_sdk` checkout (preferring sibling `modules/piper_sdk`)."""
    root = repo_root or find_repo_root()
    for candidate in (root.parent / "piper_sdk", root / "piper_sdk"):
        if (candidate / "piper_sdk").is_dir():
            return candidate
    return None


def ensure_repo_paths(repo_root: Path | None = None) -> Path:
    """Ensure SongLing_Arm root, shared piper_sdk, and openpi-client are importable."""
    root = repo_root or find_repo_root()
    candidates = [openpi_client_src(root), root]
    sdk_dir = piper_sdk_root(root)
    if sdk_dir is not None:
        candidates.insert(1, sdk_dir)
    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return root
