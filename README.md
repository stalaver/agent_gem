# Agent Gem

Gemma 4 e4b powered stock analyst assistant — runs fully locally via Ollama.

Analyzes companies through a value-investing lens: business model, economic moat, competitive landscape, future risks, and margin of safety. Feed it earnings calls, annual reports, and analyst PDFs. Ask it anything about stocks.

---

## What it does

- **Company analysis** — moat type, business model, competitive differentiation, risk factors
- **Fundamental data** — revenue trends, margins, cash flow, balance sheet via Alpha Vantage
- **Price history** — what happened to a stock during a specific month or year
- **News research** — searches DuckDuckGo for current news and sentiment on any company
- **Document Q&A** — ingest earnings call PDFs, 10-Ks, analyst reports and ask questions about them
- **Runs 100% locally** — Gemma 4 e4b via Ollama, embeddings via nomic-embed-text, no OpenAI key needed

---

## Requirements

- **OS:** Python 3.11+ on macOS, Linux, or Windows. The project is most often tested on macOS with Apple Silicon; other platforms are supported.
- **Ollama** — required at runtime. The recommended [Quick start](#quick-start-recommended) tries to install or start Ollama for you; if that fails, install manually from [ollama.com/download](https://ollama.com/download) (fallback only).
- **RAM:** `gemma4:e4b` is heavier; `gemma4:e2b` is lighter — pick during setup (see below). Roughly **~16 GB system RAM** is a comfortable target for e4b; use e2b or a smaller `OLLAMA_MODEL` if constrained.
- **Alpha Vantage** API key (free, 25 calls/day) — [get one here](https://www.alphavantage.co/support/#api-key). The setup command can paste it into `.env` for you.

---

## Quick start (recommended)

Install the package (from [PyPI](https://pypi.org/project/agent-gem/) once published, or from a clone — see [From source](#from-source-developers)):

```bash
pipx install agent-gem
```

Pick a **project directory** where Agent Gem will store `.env`, `chroma_db/`, and `data/` (example: a new folder in your home directory). Then run the guided setup — **one command** on macOS, Linux, or Windows:

```bash
mkdir -p ~/agent-gem-work && cd ~/agent-gem-work
agent-gem-setup
```

`agent-gem-setup` will, in order:

1. Try to **install or start [Ollama](https://ollama.com)** when the API is not reachable (e.g. `brew install ollama` on macOS, `winget` on Windows when available, install script on Linux). If automatic install fails or needs a new terminal for `PATH`, it prints a short fallback link to [ollama.com/download](https://ollama.com/download).
2. Let you choose **`gemma4:e2b`** (lighter) vs **`gemma4:e4b`** (default quality), then run `ollama pull` for that model and for **`nomic-embed-text`** (embeddings).
3. Prompt you to **paste your Alpha Vantage API key** and write it into `.env` (no manual file editing).
4. Start the **`agent-gem`** REPL (unless you pass `--no-run`).

Useful flags:

| Flag | Meaning |
|------|---------|
| `--project-dir PATH` | Where to create `.env`, `data/`, `chroma_db/` (default: current directory) |
| `--model gemma4:e2b` or `gemma4:e4b` | Skip the interactive model menu |
| `--alpha-vantage-key KEY` | Skip the key prompt (useful for automation) |
| `--no-run` | Configure and pull models only; run `agent-gem` yourself later |
| `--non-interactive` | Use defaults; requires `--alpha-vantage-key` if the key is not already set |

Equivalent: `python -m agent_gem.setup` (same options).

### Optional: double-click on macOS

From a git checkout, you can double-click **`scripts/Start Agent Gem.command`** (after `chmod +x`) to run the same setup against the repository root. If `agent-gem-setup` is on your `PATH` (e.g. after `pipx install`), it is used; otherwise the script tries `uv run` or `python3 -m agent_gem.setup` with `PYTHONPATH` set for local development.

---

## From source (developers)

```bash
git clone <this repository>
cd agent_gem
uv sync
```

Run the guided setup using the repo as the project directory:

```bash
uv run agent-gem-setup --project-dir .
```

Or install into a dedicated folder:

```bash
uv run agent-gem-setup --project-dir ~/agent-gem-work
```

To install the package in editable mode without the setup wizard:

```bash
uv sync
cp .env.example .env
# set ALPHA_VANTAGE_API_KEY in .env, install Ollama and pull models (see Configuration)
uv run agent-gem
```

---

## Manual setup (without `agent-gem-setup`)

If you prefer to install Ollama and dependencies yourself:

1. Install [Ollama](https://ollama.com/download) and pull `gemma4:e4b` or `gemma4:e2b` plus `nomic-embed-text`.
2. Install the project with **uv** or **pip** (`pip install -e .` from a clone, or `uv sync`).
3. Copy `.env.example` to `.env` and set `ALPHA_VANTAGE_API_KEY` and `OLLAMA_MODEL`.
4. Run `agent-gem` or `python -m agent_gem.cli` from the project directory.

**Windows** virtualenv activation: `.venv\Scripts\activate` (cmd or PowerShell). **Linux/macOS:** `source .venv/bin/activate`.

---

## Usage

The agent launches an interactive REPL. Type your question and press Enter.

### Example queries

```
[agent-gem] > Analyze Apple's business model and economic moat

[agent-gem] > What happened to NVDA stock in October 2024?

[agent-gem] > Compare Microsoft Azure and Google Cloud — who has the better position?

[agent-gem] > What are Tesla's biggest risks over the next 3 years?

[agent-gem] > Is Nvidia overvalued at current prices given its AI exposure?

[agent-gem] > What's the margin of safety thesis for Berkshire Hathaway?
```

### Special commands

| Command | Description |
|---|---|
| `/ingest <path>` | Ingest a PDF file into the knowledge base |
| `/ingest data/documents/` | Ingest all PDFs in a folder |
| `/docs` | List all ingested documents |
| `/clear` | Clear conversation history |
| `/tools` | List all available tools |
| `/help` | Show help |
| `/quit` | Exit |

### Working with documents

Drop PDFs (earnings calls, 10-Ks, analyst reports) into `data/documents/`, then ingest them:

```
[agent-gem] > /ingest data/documents/AAPL_Q3_2025_earnings.pdf
Ingested: AAPL_Q3_2025_earnings.pdf (22 pages, 87 chunks)

[agent-gem] > What did Tim Cook say about services growth in the last earnings call?

[agent-gem] > What guidance did the CFO give for gross margins?
```

---

## How it works

```
CLI (prompt_toolkit + rich)
    │
    ▼
LangGraph StateGraph
    │
    ├── agent node  ── Gemma 4 e4b (Ollama) with 6 tools bound
    │       │
    │       ▼ tool calls
    ├── tools node
    │       ├── get_stock_overview    (Alpha Vantage)
    │       ├── get_fundamentals      (Alpha Vantage — income stmt, balance sheet, cash flow)
    │       ├── get_price_history     (yfinance)
    │       ├── search_news           (DuckDuckGo)
    │       ├── search_web            (DuckDuckGo)
    │       ├── query_documents       (ChromaDB + nomic-embed-text)
    │       ├── ingest_pdf            (PyPDF + ChromaDB)
    │       └── list_documents
    │
    └── returns to agent for synthesis → final response
```

API responses are cached to `data/cache/` for 24 hours so you don't burn through the Alpha Vantage free-tier limit (25 calls/day).

---

## Project structure

```
agent_gem/
├── pyproject.toml              # dependencies (uv/pip)
├── .env.example                # copy to .env and add your API key
├── scripts/
│   └── Start Agent Gem.command # optional macOS: runs agent-gem-setup for this repo
├── data/
│   ├── documents/              # drop PDFs here for ingestion
│   └── cache/                  # auto-created API response cache
├── chroma_db/                  # auto-created vector store (gitignored)
└── src/agent_gem/
    ├── config.py               # settings via pydantic-settings
    ├── dotenv_edit.py          # helpers for setup (.env upsert)
    ├── setup/                  # agent-gem-setup (Ollama + models + .env + launch)
    ├── agent/
    │   ├── graph.py            # LangGraph StateGraph
    │   ├── state.py            # AgentState
    │   └── prompts.py          # analyst system prompt
    ├── tools/
    │   ├── financial.py        # Alpha Vantage + yfinance tools
    │   ├── news.py             # DuckDuckGo tools
    │   └── documents.py        # PDF ingestion + RAG
    └── cli.py                  # interactive REPL
```

---

## Configuration

All settings can be overridden in `.env`:

| Variable | Default | Description |
|---|---|---|
| `ALPHA_VANTAGE_API_KEY` | *(required)* | Your Alpha Vantage API key |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `gemma4:e4b` | LLM model to use |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model for RAG |
| `CACHE_TTL_SECONDS` | `86400` | API response cache duration (seconds) |
| `NEWS_MAX_RESULTS` | `8` | Number of news results per search |
| `RAG_TOP_K` | `5` | Number of document chunks to retrieve |

---

## Publishing to PyPI (maintainers)

1. Bump the `version` in [pyproject.toml](pyproject.toml).
2. Build: `uv build` (wheels and sdist under `dist/`).
3. Upload: `uv publish` or `twine upload dist/*` using your [PyPI](https://pypi.org) credentials or [trusted publishing](https://docs.pypi.org/trusted-publishers/).

After the first release, users can run `pipx install agent-gem` as described in [Quick start](#quick-start-recommended).

---

## License

MIT
