"""
Interactive CLI REPL for Agent Gem.

Usage:
    python -m agent_gem.cli
    agent-gem       (if installed via pip/uv)

Special commands:
    /ingest <path>  Ingest a PDF or folder of PDFs into the knowledge base
    /docs           List all ingested documents
    /clear          Clear the conversation history
    /tools          Show available tools
    /help           Show this help message
    /quit or /exit  Exit the REPL
"""

import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich import box

console = Console()

# Tool results shorter than this are likely errors — show a preview
_TOOL_RESULT_SHORT_THRESHOLD = 300


HELP_TEXT = """
## Agent Gem — Stock Analyst

**Natural language queries:**
```
Analyze Apple's business model and moat
What happened to NVDA stock in October 2024?
Compare Microsoft and Google's cloud businesses
What are Tesla's biggest risk factors right now?
Is Nvidia overvalued at current prices?
```

**Special commands:**
```
/ingest <path>     Ingest a PDF file or folder of PDFs
/docs              List all ingested documents
/clear             Clear conversation history
/tools             Show available tools
/help              Show this help
/quit              Exit
```
"""


def print_welcome() -> None:
    console.print()
    console.print(Panel(
        Text.from_markup(
            "[bold green]Agent Gem[/bold green]  [dim]·[/dim]  "
            "[cyan]Gemma 4 e4b Stock Analyst[/cyan]\n"
            "[dim]Type /help for commands, /quit to exit[/dim]"
        ),
        box=box.ROUNDED,
        padding=(1, 2),
    ))
    console.print()


def print_tool_call(tool_name: str, tool_input: dict) -> None:
    label = Text()
    label.append("  ⚙ ", style="dim yellow")
    label.append(f"{tool_name}", style="bold yellow")
    args_preview = ", ".join(f"{k}={repr(v)}" for k, v in tool_input.items())
    label.append(f"({args_preview})", style="dim")
    console.print(label)


def print_tool_result(tool_name: str, content: str) -> None:
    """
    Display a tool result status line.
    - Shows char count for healthy results.
    - Shows a preview of the content when it's suspiciously short (likely an error).
    """
    n = len(content)
    is_short = n < _TOOL_RESULT_SHORT_THRESHOLD

    if is_short:
        # Show the actual content so errors are visible at a glance
        preview = content.strip().replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:117] + "..."
        console.print(
            f"  [yellow]⚠[/yellow] [dim]{tool_name}[/dim] "
            f"[yellow]({n} chars)[/yellow][dim]: {preview}[/dim]"
        )
    else:
        console.print(
            f"  [green]✓[/green] [dim]{tool_name} returned {n:,} chars[/dim]"
        )


def print_agent_response(content: str) -> None:
    console.print()
    console.print(Markdown(content))
    console.print()


def print_error(msg: str) -> None:
    console.print(f"[bold red]Error:[/bold red] {msg}")


def handle_ingest_command(arg: str) -> str:
    """Run the ingest_pdf tool directly from the CLI."""
    from agent_gem.tools.documents import ingest_pdf
    if not arg:
        return "Usage: /ingest <path-to-pdf-or-folder>"
    result = ingest_pdf.invoke({"path": arg})
    return result


def handle_docs_command() -> str:
    from agent_gem.tools.documents import list_documents
    return list_documents.invoke({})


def run_graph_streaming(user_input: str, messages: list) -> tuple[str, list]:
    """
    Send a message to the agent graph and stream updates in real-time.

    Uses graph.stream(stream_mode="updates") so each node's output arrives
    as it completes — tool calls and their results are printed immediately
    rather than after the full graph run finishes.

    Returns (final_response_text, updated_full_message_list).
    """
    from agent_gem.agent.graph import get_graph

    graph = get_graph()
    new_messages = list(messages) + [HumanMessage(content=user_input)]
    state = {
        "messages": new_messages,
        "tickers": [],
        "documents_loaded": [],
        "wants_report": False,
    }

    console.print(Rule(style="dim"))

    final_text = ""
    final_messages: list = []

    # stream_mode="updates" delivers one chunk per node as it completes,
    # letting us display tool calls and results as they happen.
    for chunk in graph.stream(state, stream_mode="updates"):
        for node_name, node_data in chunk.items():
            msgs = node_data.get("messages", [])
            for msg in msgs:
                if isinstance(msg, AIMessage):
                    # Tool calls — print each one as it's requested
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            print_tool_call(tc["name"], tc.get("args", {}))
                    # Final text content (no tool calls = terminal response)
                    if msg.content and not (hasattr(msg, "tool_calls") and msg.tool_calls):
                        final_text = msg.content

                elif isinstance(msg, ToolMessage):
                    tool_name = msg.name if hasattr(msg, "name") else "tool"
                    print_tool_result(tool_name, msg.content or "")

        # Keep track of the last full message list from any node update
        for node_data in chunk.values():
            if "messages" in node_data:
                final_messages = node_data["messages"]

    # The graph merges all messages via add_messages; the final state has them all.
    # If streaming didn't give us the full list, fall back to a regular invoke result.
    if not final_messages:
        final_messages = new_messages

    return final_text, final_messages


def run_repl() -> None:
    print_welcome()

    # Check Ollama connectivity on startup
    try:
        import httpx
        from agent_gem.config import settings
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        models = [m["name"] for m in resp.json().get("models", [])]
        if settings.ollama_model not in models and not any(
            settings.ollama_model in m for m in models
        ):
            console.print(
                f"[yellow]Warning:[/yellow] Model [cyan]{settings.ollama_model}[/cyan] "
                f"not found in Ollama. Pull it with:\n"
                f"  [bold]ollama pull {settings.ollama_model}[/bold]\n"
            )
    except Exception:
        console.print(
            "[yellow]Warning:[/yellow] Cannot connect to Ollama at "
            f"[cyan]{settings.ollama_base_url}[/cyan]. "
            "Make sure Ollama is running: [bold]ollama serve[/bold]\n"
        )

    # Check Alpha Vantage key
    from agent_gem.config import settings
    if not settings.has_alpha_vantage_key():
        console.print(
            "[yellow]Note:[/yellow] ALPHA_VANTAGE_API_KEY not set. "
            "Fundamental data tools will be unavailable. "
            "Copy [cyan].env.example[/cyan] to [cyan].env[/cyan] and add your key.\n"
        )

    messages: list = []

    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory

        history_file = Path.home() / ".agent_gem_history"
        session: PromptSession = PromptSession(
            history=FileHistory(str(history_file)),
            auto_suggest=AutoSuggestFromHistory(),
        )

        def get_input() -> str:
            return session.prompt("\n[agent-gem] > ")

    except ImportError:
        def get_input() -> str:  # type: ignore[misc]
            return input("\n[agent-gem] > ")

    while True:
        try:
            user_input = get_input().strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        # --- Special commands ---
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            console.print("[dim]Goodbye.[/dim]")
            break

        if user_input.lower() == "/help":
            console.print(Markdown(HELP_TEXT))
            continue

        if user_input.lower() == "/clear":
            messages = []
            console.print("[dim]Conversation history cleared.[/dim]")
            continue

        if user_input.lower() == "/tools":
            from agent_gem.agent.graph import ALL_TOOLS
            lines = ["## Available Tools\n"]
            for t in ALL_TOOLS:
                first_line = (t.description or "").split("\n")[0].strip()
                lines.append(f"- **{t.name}**: {first_line}")
            console.print(Markdown("\n".join(lines)))
            continue

        if user_input.lower() == "/docs":
            result = handle_docs_command()
            console.print(Markdown(result))
            continue

        if user_input.lower().startswith("/ingest"):
            arg = user_input[len("/ingest"):].strip()
            with console.status("[dim]Ingesting documents...[/dim]", spinner="dots"):
                result = handle_ingest_command(arg)
            console.print(Markdown(result))
            continue

        # --- Agent query ---
        try:
            final_text, messages = run_graph_streaming(user_input, messages)
            if final_text:
                print_agent_response(final_text)
            else:
                console.print("[dim]No response generated.[/dim]")
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/dim]")
            continue
        except Exception as exc:
            print_error(str(exc))
            import traceback
            console.print(f"[dim]{traceback.format_exc()}[/dim]")


def main() -> None:
    try:
        run_repl()
    except Exception as exc:
        console.print(f"[bold red]Fatal error:[/bold red] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
