"""
Cross-platform first-run setup: install/start Ollama when possible, pull models,
write .env (including pasted Alpha Vantage key), then launch the agent REPL.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from importlib import resources
from pathlib import Path

from rich.console import Console

from agent_gem.dotenv_edit import (
    ensure_env_file,
    is_placeholder_alpha_vantage_key,
    parse_env_value,
    upsert_env_key,
    write_env_with_keys,
)
from agent_gem.setup.ollama_util import (
    DEFAULT_OLLAMA_BASE,
    install_ollama_for_platform,
    ollama_api_up,
    ollama_binary,
    open_ollama_app_macos,
    spawn_ollama_serve,
    wait_for_api,
)

MODEL_E2B = "gemma4:e2b"
MODEL_E4B = "gemma4:e4b"
EMBED_MODEL = "nomic-embed-text"
_VALID_MODELS = (MODEL_E2B, MODEL_E4B)


def _load_default_template() -> str:
    try:
        pkg_files = resources.files("agent_gem.setup")
        path = pkg_files.joinpath("default_env.example")
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except (OSError, FileNotFoundError, ModuleNotFoundError):
        pass
    # Development checkout: repo .env.example next to cwd
    repo_example = Path.cwd() / ".env.example"
    if repo_example.is_file():
        return repo_example.read_text(encoding="utf-8")
    raise RuntimeError(
        "Could not load bundled default_env.example. Reinstall agent-gem or add .env.example to the project root.",
    )


def _resolve_model(console: Console, args: argparse.Namespace) -> str:
    if args.model:
        if args.model not in _VALID_MODELS:
            console.print(f"[red]--model must be one of: {', '.join(_VALID_MODELS)}[/red]")
            raise SystemExit(2)
        return args.model
    if args.non_interactive:
        return MODEL_E4B
    console.print(
        "\n[bold]Choose Gemma model[/bold] (VRAM / RAM friendly vs default quality):\n"
        f"  [cyan]1[/cyan]) {MODEL_E2B} — lighter, better for limited RAM\n"
        f"  [cyan]2[/cyan]) {MODEL_E4B} — default, higher quality\n",
    )
    choice = input("Enter 1 or 2 [2]: ").strip() or "2"
    if choice == "1":
        return MODEL_E2B
    return MODEL_E4B


def _ensure_ollama_reachable(console: Console, ollama_base: str) -> None:
    if ollama_api_up(ollama_base):
        console.print("[dim]Ollama API is reachable.[/dim]")
        return

    console.print("[yellow]Ollama API is not reachable. Trying to install or start Ollama…[/yellow]")

    if not ollama_binary():
        installed = install_ollama_for_platform()
        if not installed:
            console.print(
                "[red]Automatic Ollama install failed or is unavailable on this system.[/red]\n"
                "Install Ollama from [link=https://ollama.com/download]https://ollama.com/download[/link], "
                "then run [cyan]agent-gem-setup[/cyan] again.",
            )
            raise SystemExit(1)

    # winget / brew may require a new shell for PATH — recheck
    if not ollama_binary():
        console.print(
            "[red]The [cyan]ollama[/cyan] command was not found after install.[/red]\n"
            "Close this terminal, open a new one, and run [cyan]agent-gem-setup[/cyan] again.\n"
            "If it still fails, install from [link=https://ollama.com/download]https://ollama.com/download[/link].",
        )
        raise SystemExit(1)

    if not ollama_api_up(ollama_base):
        opened = open_ollama_app_macos()
        if opened:
            console.print("[dim]Launched Ollama (macOS). Waiting for API…[/dim]")
        spawn_ollama_serve()
        console.print("[dim]Started [cyan]ollama serve[/cyan] in the background (if needed). Waiting…[/dim]")

    if wait_for_api(ollama_base):
        console.print("[green]Ollama is ready.[/green]")
        return

    console.print(
        "[red]Timed out waiting for the Ollama API.[/red]\n"
        "Ensure Ollama is running (open the Ollama app on macOS / Windows, or run [cyan]ollama serve[/cyan] on Linux), "
        "then run [cyan]agent-gem-setup[/cyan] again.",
    )
    raise SystemExit(1)


def _pull_models(console: Console, llm_model: str) -> None:
    binary = ollama_binary()
    if not binary:
        console.print("[red]ollama CLI missing; cannot pull models.[/red]")
        raise SystemExit(1)
    for tag in (llm_model, EMBED_MODEL):
        console.print(f"[cyan]Pulling {tag} …[/cyan] (this may take several minutes)")
        r = subprocess.run([binary, "pull", tag], check=False)
        if r.returncode != 0:
            console.print(f"[red]ollama pull {tag} failed (exit {r.returncode}).[/red]")
            raise SystemExit(r.returncode)


def _prompt_alpha_vantage_key(console: Console, existing: str, args: argparse.Namespace) -> str:
    if args.alpha_vantage_key:
        return args.alpha_vantage_key.strip()
    if not is_placeholder_alpha_vantage_key(existing):
        return existing.strip()
    if args.non_interactive:
        console.print(
            "[red]Alpha Vantage API key is missing. Pass [cyan]--alpha-vantage-key[/cyan] in non-interactive mode.[/red]",
        )
        raise SystemExit(1)
    console.print(
        "\n[bold]Alpha Vantage[/bold] — free key (25 calls/day):\n"
        "[link=https://www.alphavantage.co/support/#api-key]https://www.alphavantage.co/support/#api-key[/link]\n",
    )
    key = input("Paste your API key and press Enter: ").strip()
    if is_placeholder_alpha_vantage_key(key):
        console.print("[red]A valid API key is required.[/red]")
        raise SystemExit(1)
    return key


def _run_agent(project_dir: Path) -> int:
    return subprocess.call([sys.executable, "-m", "agent_gem.cli"], cwd=project_dir)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install Ollama if needed, pull Gemma + embedding models, configure .env, and run Agent Gem.",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for .env, data/, and chroma_db/ (default: current directory).",
    )
    parser.add_argument(
        "--model",
        choices=list(_VALID_MODELS),
        default=None,
        help=f"LLM model tag (default: interactive or {MODEL_E4B}).",
    )
    parser.add_argument(
        "--alpha-vantage-key",
        default=None,
        help="Set ALPHA_VANTAGE_API_KEY without prompting (useful for CI).",
    )
    parser.add_argument(
        "--no-run",
        action="store_true",
        help="Configure and pull models but do not start the REPL.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="No prompts; use defaults unless --model / --alpha-vantage-key are set.",
    )
    args = parser.parse_args()

    console = Console()
    project_dir = args.project_dir.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "data" / "documents").mkdir(parents=True, exist_ok=True)
    (project_dir / "data" / "cache").mkdir(parents=True, exist_ok=True)

    template = _load_default_template()
    env_path = project_dir / ".env"
    ensure_env_file(env_path, template)

    env_text = env_path.read_text(encoding="utf-8")
    ollama_base = parse_env_value(env_text, "OLLAMA_BASE_URL").strip() or DEFAULT_OLLAMA_BASE
    if not ollama_base.startswith("http"):
        ollama_base = DEFAULT_OLLAMA_BASE

    _ensure_ollama_reachable(console, ollama_base)

    llm_model = _resolve_model(console, args)

    # Persist model choice before pulls (survives failure + retry)
    content = env_path.read_text(encoding="utf-8")
    content = upsert_env_key(content, "OLLAMA_MODEL", llm_model)
    env_path.write_text(content, encoding="utf-8")

    _pull_models(console, llm_model)

    env_text = env_path.read_text(encoding="utf-8")
    current_key = parse_env_value(env_text, "ALPHA_VANTAGE_API_KEY")
    api_key = _prompt_alpha_vantage_key(console, current_key, args)

    write_env_with_keys(
        env_path,
        template,
        {
            "ALPHA_VANTAGE_API_KEY": api_key,
            "OLLAMA_MODEL": llm_model,
        },
    )

    console.print("[green]Configuration saved to[/green] " + str(env_path))

    if args.no_run:
        console.print("[dim]Skipping REPL (--no-run). Run [cyan]agent-gem[/cyan] from this directory.[/dim]")
        return 0

    console.print("\n[bold]Starting Agent Gem…[/bold] (Ctrl+C or /quit to exit)\n")
    return _run_agent(project_dir)
