#!/usr/bin/env bash
# Double-click in Finder to run the same guided setup as `agent-gem-setup` for this repo.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT" || exit 1
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
if command -v agent-gem-setup >/dev/null 2>&1; then
  exec agent-gem-setup --project-dir "$ROOT" "$@"
fi
if command -v uv >/dev/null 2>&1; then
  exec uv run agent-gem-setup --project-dir "$ROOT" "$@"
fi
exec python3 -m agent_gem.setup --project-dir "$ROOT" "$@"
