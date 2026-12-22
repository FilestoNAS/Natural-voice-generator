"""App version shown in the UI header: the release number plus the git commit."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from nvg import __version__

_REPO = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def app_version() -> str:
    """'v0.19.0 · 150b9df · 2026-12-22', or just 'v0.19.0' without git."""
    label = f"v{__version__}"
    kwargs: dict[str, object] = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):  # Windows: no console flash
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO), "log", "-1", "--format=%h %cs"],
            capture_output=True, text=True, timeout=5, check=True, **kwargs,
        ).stdout.split()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return label
    return " · ".join([label, *out]) if len(out) == 2 else label
