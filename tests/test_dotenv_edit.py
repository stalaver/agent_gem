"""Tests for .env upsert helpers."""

from pathlib import Path

from agent_gem.dotenv_edit import (
    ensure_env_file,
    format_env_value,
    is_placeholder_alpha_vantage_key,
    parse_env_value,
    upsert_env_key,
    write_env_with_keys,
)


def test_format_env_value_simple() -> None:
    assert format_env_value("abc123") == "abc123"


def test_format_env_value_quotes_when_needed() -> None:
    assert format_env_value('say "hi"') == '"say \\"hi\\""'
    assert format_env_value("a b") == '"a b"'


def test_upsert_env_key_replace() -> None:
    text = "FOO=1\nALPHA_VANTAGE_API_KEY=old\nBAR=2\n"
    out = upsert_env_key(text, "ALPHA_VANTAGE_API_KEY", "newkey")
    assert "ALPHA_VANTAGE_API_KEY=newkey" in out
    assert "FOO=1" in out
    assert "old" not in out


def test_upsert_env_key_export_prefix() -> None:
    text = "export ALPHA_VANTAGE_API_KEY=old\n"
    out = upsert_env_key(text, "ALPHA_VANTAGE_API_KEY", "x")
    assert out.strip() == "export ALPHA_VANTAGE_API_KEY=x"


def test_upsert_env_key_append() -> None:
    text = "# comment\nFOO=1\n"
    out = upsert_env_key(text, "ALPHA_VANTAGE_API_KEY", "k")
    assert out.endswith("ALPHA_VANTAGE_API_KEY=k\n")
    assert "# comment" in out


def test_upsert_env_key_empty_file() -> None:
    out = upsert_env_key("", "OLLAMA_MODEL", "gemma4:e2b")
    assert out == "OLLAMA_MODEL=gemma4:e2b\n"


def test_parse_env_value() -> None:
    text = 'ALPHA_VANTAGE_API_KEY="quoted"\nOTHER=x\n'
    assert parse_env_value(text, "ALPHA_VANTAGE_API_KEY") == "quoted"
    assert parse_env_value(text, "OTHER") == "x"
    assert parse_env_value(text, "MISSING") == ""


def test_parse_env_value_export_prefix() -> None:
    text = "export ALPHA_VANTAGE_API_KEY=plain\n"
    assert parse_env_value(text, "ALPHA_VANTAGE_API_KEY") == "plain"


def test_is_placeholder_alpha_vantage_key() -> None:
    assert is_placeholder_alpha_vantage_key("") is True
    assert is_placeholder_alpha_vantage_key("your_api_key_here") is True
    assert is_placeholder_alpha_vantage_key("real") is False


def test_write_env_with_keys_roundtrip(tmp_path: Path) -> None:
    template = "ALPHA_VANTAGE_API_KEY=your_api_key_here\nOLLAMA_MODEL=gemma4:e4b\n"
    env_path = tmp_path / ".env"
    write_env_with_keys(env_path, template, {"ALPHA_VANTAGE_API_KEY": "secret", "OLLAMA_MODEL": "gemma4:e2b"})
    body = env_path.read_text(encoding="utf-8")
    assert "ALPHA_VANTAGE_API_KEY=secret" in body
    assert "gemma4:e2b" in body


def test_ensure_env_file_creates(tmp_path: Path) -> None:
    p = tmp_path / ".env"
    content = ensure_env_file(p, "X=1\n")
    assert content == "X=1\n"
    assert p.read_text(encoding="utf-8") == "X=1\n"
