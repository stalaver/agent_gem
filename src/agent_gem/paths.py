"""Platform-aware locations for Agent Gem's local application data."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Mapping


@dataclass(frozen=True)
class AppPaths:
    """Locations used by Agent Gem for persistent and cached local data."""

    data_dir: Path
    cache_dir: Path
    chroma_db_dir: Path
    documents_dir: Path
    history_file: Path


def get_app_paths(
    *,
    platform_name: str | None = None,
    home_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> AppPaths:
    """Resolve application paths without creating anything on disk.

    Arguments are injectable so platform-specific behavior can be tested without
    changing the host process or writing to the real user's home directory.
    """
    platform_name = platform_name or sys.platform
    home = home_dir or Path.home()
    env = environ if environ is not None else os.environ

    if platform_name == "win32":
        roaming = Path(env.get("APPDATA", home / "AppData" / "Roaming"))
        local = Path(env.get("LOCALAPPDATA", home / "AppData" / "Local"))
        data_dir = roaming / "Agent Gem"
        cache_dir = local / "Agent Gem" / "cache"
    elif platform_name == "darwin":
        data_dir = home / "Library" / "Application Support" / "Agent Gem"
        cache_dir = home / "Library" / "Caches" / "Agent Gem"
    else:
        data_root = Path(env.get("XDG_DATA_HOME", home / ".local" / "share"))
        cache_root = Path(env.get("XDG_CACHE_HOME", home / ".cache"))
        data_dir = data_root / "agent-gem"
        cache_dir = cache_root / "agent-gem"

    return AppPaths(
        data_dir=data_dir,
        cache_dir=cache_dir,
        chroma_db_dir=data_dir / "chroma_db",
        documents_dir=data_dir / "documents",
        history_file=home / ".agent_gem_history",
    )
