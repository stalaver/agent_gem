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

- **OS:** Python and Ollama are cross-platform. macOS on Apple Silicon is the environment this repo is most often tested on; Windows and Linux work with the same steps (see [Setup (Windows and Linux)](#setup-windows-and-linux)).
- [Ollama](https://ollama.com) installed
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- Enough RAM for the chosen models (Gemma 4 e4b is large — roughly **~16 GB system RAM** is a comfortable target; use a smaller `OLLAMA_MODEL` in `.env` if your machine is constrained)
- Alpha Vantage API key (free, 25 calls/day) — [get one here](https://www.alphavantage.co/support/#api-key)

### Where Agent Gem stores local data

Agent Gem stores its database, documents, and API cache in a user-level application
location. These locations do not depend on the directory from which you launch the
command:

- **macOS:** `~/Library/Application Support/Agent Gem/`
- **Windows:** `%APPDATA%\Agent Gem\`
- **Linux:** `~/.local/share/agent-gem/`

The cache is stored in the platform cache location (`~/Library/Caches/Agent Gem/`
on macOS, `%LOCALAPPDATA%\Agent Gem\cache\` on Windows, and
`~/.cache/agent-gem/` on Linux). Documents and the ChromaDB database are created
under the application data directory on first launch.

You can override individual locations with `CHROMA_DB_PATH`, `DOCUMENTS_PATH`, or
`CACHE_PATH`. Existing repository-local `chroma_db/` and `data/` directories are
not moved automatically.

---

## Setup (macOS)

These steps use Homebrew. For Windows and Linux, see [Setup (Windows and Linux)](#setup-windows-and-linux).

### 1. Install Ollama and pull the models

```bash
brew install ollama
ollama serve          # start the Ollama server (keep this running)

# In a new terminal:
ollama pull gemma4:e4b          # ~5-6 GB — the analyst brain
ollama pull nomic-embed-text    # ~274 MB — for document embeddings (RAG)
```

Gemma 4 e4b uses ~5–6 GB of unified memory, running comfortably on a 16 GB M2.

### 2. Install the project

```bash
# Option A: uv (recommended)
brew install uv
uv sync

# Option B: pip + virtualenv
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Configure your API key

```bash
cp .env.example .env
# Edit .env and set your Alpha Vantage key:
# ALPHA_VANTAGE_API_KEY=your_key_here
```

When Agent Gem starts for the first time, it creates its application data
directories automatically. You can run it from any directory after installation;
runtime data is not created in the current working directory.

### 4. Run the agent

```bash
# Option A: uv
uv run agent-gem

# Option B: activated virtualenv
agent-gem

# Option C: directly
python -m agent_gem.cli
```

---

## Setup (Windows and Linux)

The application code is not macOS-specific; you need the same pieces: Ollama (with the two models), Python 3.11+, this project installed in a virtual environment, and an Alpha Vantage key in `.env`.

### 1. Install Ollama and pull the models

Install Ollama from [ollama.com/download](https://ollama.com/download) (Windows installer, or Linux instructions for your distro). When Ollama is running, the API defaults to `http://localhost:11434` — same as on macOS.

In a terminal:

```bash
ollama pull gemma4:e4b
ollama pull nomic-embed-text
```

On **Windows**, Ollama usually runs in the background after you start it from the Start menu; you may not need a separate `ollama serve` window. On **Linux**, you might run `ollama serve` in a terminal or use your distro’s service instructions if Ollama is packaged that way.

### 2. Install the project

From the repository root:

**Option A — uv (recommended)**  
Install `uv` using the [official install instructions](https://docs.astral.sh/uv/getting-started/installation/) for Windows or Linux, then:

```bash
uv sync
uv run agent-gem
```

**Option B — pip + virtualenv**

Create and activate a virtual environment, then install in editable mode.

- **Linux (bash/zsh):**

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -e .
  ```

- **Windows (Command Prompt):**

  ```bat
  python -m venv .venv
  .venv\Scripts\activate.bat
  pip install -e .
  ```

- **Windows (PowerShell):**

  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  pip install -e .
  ```

### 3. Configure your API key

Copy `.env.example` to `.env` and set `ALPHA_VANTAGE_API_KEY`.

- **Linux:** `cp .env.example .env`
- **Windows (cmd):** `copy .env.example .env`
- **Windows (PowerShell):** `Copy-Item .env.example .env`

Edit `.env` with any text editor and paste your key from [Alpha Vantage](https://www.alphavantage.co/support/#api-key).

### 4. Run the agent

With the virtualenv activated (if you used pip):

```bash
agent-gem
```

Or:

```bash
python -m agent_gem.cli
```

If you use `uv`, prefer `uv run agent-gem` from the project root without activating a venv manually.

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

API responses are cached in the platform-specific cache directory for 24 hours so you don't burn through the Alpha Vantage free-tier limit (25 calls/day).

---

## Project structure

```
agent_gem/
├── pyproject.toml              # dependencies (uv/pip)
├── .env.example                # copy to .env and add your API key
├── data/                       # legacy/development data location
│   ├── documents/              # development documents directory
│   └── cache/                  # development cache directory
├── chroma_db/                  # legacy/development vector store
└── src/agent_gem/
    ├── config.py               # settings via pydantic-settings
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
| `CHROMA_DB_PATH` | platform-specific user data directory | ChromaDB storage location |
| `DOCUMENTS_PATH` | platform-specific user data directory | PDF document storage location |
| `CACHE_PATH` | platform-specific cache directory | API response cache location |
| `CACHE_TTL_SECONDS` | `86400` | API response cache duration (seconds) |
| `NEWS_MAX_RESULTS` | `8` | Number of news results per search |
| `RAG_TOP_K` | `5` | Number of document chunks to retrieve |

---

## License

MIT
