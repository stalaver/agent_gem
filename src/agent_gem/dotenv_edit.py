"""Utilities to upsert KEY=value pairs in .env files without exposing secrets in logs."""

from __future__ import annotations

import re
from pathlib import Path


def format_env_value(value: str) -> str:
    """Format a value for a KEY=value line; quote if needed."""
    if not value:
        return '""'
    if re.search(r'[\s#"\\\']', value):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def upsert_env_key(text: str, key: str, value: str) -> str:
    """
    Replace an existing KEY= line or append KEY=value at the end.
    Preserves comments and unrelated lines. Preserves an optional `export` prefix on the same line.
    """
    formatted = format_env_value(value)
    line_pattern = re.compile(rf"^(?P<prefix>\s*export\s+)?{re.escape(key)}\s*=.*$", re.MULTILINE)

    def _repl(m: re.Match[str]) -> str:
        prefix = m.group("prefix") or ""
        return f"{prefix}{key}={formatted}"

    if line_pattern.search(text):
        return line_pattern.sub(_repl, text, count=1)

    new_line = f"{key}={formatted}"
    if text and not text.endswith("\n"):
        text = text + "\n"
    return f"{text}{new_line}\n"


def load_env_template(template_path: Path | None, fallback: str) -> str:
    """Load template text from a path, or return fallback."""
    if template_path is not None and template_path.is_file():
        return template_path.read_text(encoding="utf-8")
    return fallback


def ensure_env_file(
    env_path: Path,
    template_text: str,
) -> str:
    """
    If env_path exists, return its contents; otherwise write template_text and return it.
    """
    if env_path.is_file():
        return env_path.read_text(encoding="utf-8")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    content = template_text if template_text.endswith("\n") else template_text + "\n"
    env_path.write_text(content, encoding="utf-8")
    return content


def write_env_with_keys(
    env_path: Path,
    template_text: str,
    updates: dict[str, str],
) -> None:
    """Create .env from template if missing, then apply all key updates."""
    content = ensure_env_file(env_path, template_text)
    for key, value in updates.items():
        content = upsert_env_key(content, key, value)
    env_path.write_text(content, encoding="utf-8")


def parse_env_value(text: str, key: str) -> str:
    """Return the raw value for KEY from dotenv text (handles optional export and quotes)."""
    line_pattern = re.compile(rf"^(\s*export\s+)?{re.escape(key)}\s*=\s*(.*)$", re.MULTILINE)
    m = line_pattern.search(text)
    if not m:
        return ""
    raw = m.group(2).strip()
    if len(raw) >= 2:
        if (raw[0] == raw[-1]) and raw[0] in "\"'":
            return raw[1:-1]
    return raw


def is_placeholder_alpha_vantage_key(value: str) -> bool:
    v = value.strip()
    return not v or v == "your_api_key_here"
