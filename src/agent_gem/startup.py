"""Initialization and validation of Agent Gem's local storage."""

import os
from pathlib import Path

from agent_gem.paths import AppPaths


class StartupError(RuntimeError):
    """Raised when Agent Gem cannot initialize its local data directories."""


def initialize_app_data(paths: AppPaths) -> bool:
    """Create and validate local application directories.

    Returns ``True`` when at least one directory was created and ``False`` when
    all required directories already existed. Existing files are never removed
    or overwritten.
    """
    directories = (
        paths.data_dir,
        paths.cache_dir,
        paths.chroma_db_dir,
        paths.documents_dir,
        paths.history_file.parent,
    )
    created = False

    for directory in _unique_paths(directories):
        existed = directory.exists()
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StartupError(
                f"Unable to create Agent Gem data directory '{directory}': {exc}"
            ) from exc

        if not directory.is_dir() or not os.access(directory, os.W_OK):
            raise StartupError(
                f"Agent Gem cannot write to data directory '{directory}'. "
                "Choose a writable location with the corresponding path setting."
            )
        created = created or not existed

    return created


def _unique_paths(paths: tuple[Path, ...]) -> tuple[Path, ...]:
    """Preserve order while removing duplicate directories."""
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return tuple(unique)
