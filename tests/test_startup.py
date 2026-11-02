from pathlib import Path

import pytest

from agent_gem.paths import AppPaths
from agent_gem.startup import StartupError, initialize_app_data


def make_paths(root: Path) -> AppPaths:
    data_dir = root / "data"
    return AppPaths(
        data_dir=data_dir,
        cache_dir=root / "cache",
        chroma_db_dir=data_dir / "chroma_db",
        documents_dir=data_dir / "documents",
        history_file=root / "history" / "agent_gem_history",
    )


def test_initialize_app_data_creates_required_directories(tmp_path: Path) -> None:
    paths = make_paths(tmp_path / "application")

    assert initialize_app_data(paths) is True
    assert paths.data_dir.is_dir()
    assert paths.cache_dir.is_dir()
    assert paths.chroma_db_dir.is_dir()
    assert paths.documents_dir.is_dir()
    assert paths.history_file.parent.is_dir()


def test_initialize_app_data_is_idempotent_and_preserves_files(tmp_path: Path) -> None:
    paths = make_paths(tmp_path / "application")
    initialize_app_data(paths)
    existing_file = paths.documents_dir / "notes.txt"
    existing_file.write_text("keep me")

    assert initialize_app_data(paths) is False
    assert existing_file.read_text() == "keep me"


def test_initialize_app_data_does_not_use_current_working_directory(
    tmp_path: Path,
) -> None:
    paths = make_paths(tmp_path / "application")

    initialize_app_data(paths)

    assert not (tmp_path / "chroma_db").exists()
    assert not (tmp_path / "data").exists()


def test_initialize_app_data_raises_for_existing_file_path(tmp_path: Path) -> None:
    paths = make_paths(tmp_path / "application")
    paths.cache_dir.parent.mkdir(parents=True)
    paths.cache_dir.write_text("not a directory")

    with pytest.raises(StartupError, match="Unable to create Agent Gem data directory"):
        initialize_app_data(paths)
