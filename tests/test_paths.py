from pathlib import Path

from agent_gem.config import Settings
from agent_gem.paths import get_app_paths


HOME = Path("/home/tester")


def test_macos_defaults() -> None:
    paths = get_app_paths(platform_name="darwin", home_dir=HOME, environ={})

    assert paths.data_dir == HOME / "Library/Application Support/Agent Gem"
    assert paths.cache_dir == HOME / "Library/Caches/Agent Gem"
    assert paths.chroma_db_dir == paths.data_dir / "chroma_db"
    assert paths.documents_dir == paths.data_dir / "documents"
    assert paths.history_file == HOME / ".agent_gem_history"


def test_windows_defaults_use_appdata_locations() -> None:
    environ = {
        "APPDATA": r"C:\Users\tester\AppData\Roaming",
        "LOCALAPPDATA": r"C:\Users\tester\AppData\Local",
    }
    paths = get_app_paths(platform_name="win32", home_dir=HOME, environ=environ)

    assert paths.data_dir == Path(r"C:\Users\tester\AppData\Roaming") / "Agent Gem"
    assert paths.cache_dir == Path(r"C:\Users\tester\AppData\Local") / "Agent Gem" / "cache"


def test_linux_defaults_honor_xdg_directories() -> None:
    environ = {
        "XDG_DATA_HOME": "/custom/data",
        "XDG_CACHE_HOME": "/custom/cache",
    }
    paths = get_app_paths(platform_name="linux", home_dir=HOME, environ=environ)

    assert paths.data_dir == Path("/custom/data/agent-gem")
    assert paths.cache_dir == Path("/custom/cache/agent-gem")


def test_settings_path_environment_variables_override_defaults(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        chroma_db_path=str(tmp_path / "chroma"),
        documents_path=str(tmp_path / "documents"),
        cache_path=str(tmp_path / "cache"),
    )

    assert settings.resolved_chroma_db_path() == (tmp_path / "chroma").resolve()
    assert settings.resolved_documents_path() == (tmp_path / "documents").resolve()
    assert settings.resolved_cache_path() == (tmp_path / "cache").resolve()


def test_settings_reads_path_environment_variables(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("DOCUMENTS_PATH", str(tmp_path / "documents"))
    monkeypatch.setenv("CACHE_PATH", str(tmp_path / "cache"))

    settings = Settings(_env_file=None)

    assert settings.resolved_chroma_db_path() == (tmp_path / "chroma").resolve()
    assert settings.resolved_documents_path() == (tmp_path / "documents").resolve()
    assert settings.resolved_cache_path() == (tmp_path / "cache").resolve()


def test_defaults_are_not_relative_to_current_working_directory() -> None:
    paths = get_app_paths(platform_name="linux", home_dir=HOME, environ={})

    assert not paths.data_dir.is_relative_to(Path.cwd())
    assert not paths.cache_dir.is_relative_to(Path.cwd())
