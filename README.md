# 🖥️ Local AI Agent Workstation

[![CI](https://github.com/AbhijeetP15/local-ai-agent-workstation/actions/workflows/ci.yml/badge.svg)](https://github.com/AbhijeetP15/local-ai-agent-workstation/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://local-ai-agent-workstation.onrender.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

A personal team of AI agents that runs **fully on a local LLM** through Ollama. A **LangGraph supervisor** routes
each request to one of three specialists: a **Researcher** that searches the web and reads pages to give sourced
answers, an **Outreach** agent that reads and sends your email, and a **Day planner** that answers questions about
your schedule and books, moves or cancels events. The agents work through **web, Gmail, Google Calendar, document
and file tools exposed over MCP with FastMCP**, search your own documents with **RAG over ChromaDB**, and **must get
your approval before sending any email, changing your calendar or writing a file**. An **evaluation harness**
measures routing and tool-call accuracy across 26 test tasks.

**[▶ Try the live demo](https://local-ai-agent-workstation.onrender.com)**. The demo runs on free hosting with a
**sample inbox and calendar** (nothing is really sent) and a free-tier LLM API, so the first load after a quiet
period can take about a minute while the server wakes up. Run it locally to connect your real Gmail and Calendar.

> **About the demo data:** everything in the demo is made up. The documents, the inbox (a recruiter at the fictional
> Contoso AI, a manager, a friend) and the calendar are sample data generated around today's date, and "sent" emails
> are saved to a sandbox outbox instead of being delivered. The sandbox resets every time the server restarts, and
> **Reset sandbox** restores it at any time. Web research is real: the Researcher searches the live web.
> The LLM API key lives only in the server's environment; visitors use the model through the app and never see it.

![Live agent board: an agent paused at the approval gate](docs/Screenshot-Ai-workstation.png)

## Tech stack and skills

| Area | Technologies and skills |
|---|---|
| **Languages** | Python 3.11+ (async/await, type hints, Pydantic), HTML/CSS |
| **AI agents** | LangGraph (multi-agent supervisor, state graphs, checkpointing, `interrupt()` for human-in-the-loop), LangChain Core (tool calling, structured output) |
| **LLMs** | Ollama (local `qwen2.5`), Google Gemini API (Groq also supported), provider switching, client-side rate limiting, prompt engineering |
| **Tool protocol** | Model Context Protocol (MCP) with FastMCP: tool servers, tool annotations, in-memory and stdio transports |
| **RAG** | ChromaDB vector store, document chunking, local ONNX embeddings (all-MiniLM-L6-v2), semantic search |
| **Integrations** | Gmail API and Google Calendar API (OAuth 2.0), DuckDuckGo search, web scraping with httpx and BeautifulSoup |
| **Evaluation** | Custom eval harness (routing, tool-call and answer accuracy, approval compliance), reproducible runs with a pinned clock and recorded web pages |
| **Safety and security** | Human approval gate, fail-closed permissions, sandboxed file access (path traversal protection), SSRF protection, secrets kept out of code |
| **Testing** | pytest and pytest-asyncio with a scripted fake LLM (62 offline tests), Ruff linting and formatting |
| **DevOps** | Docker, Docker Compose, GitHub Actions CI (lint, tests, Docker build and smoke test), Render deployment (infrastructure as code with `render.yaml`) |
| **Frontend** | Gradio 6 with custom HTML/CSS: a live, streaming agent dashboard |

## Features

| | |
|---|---|
| 🧭 **Supervisor routing** | A LangGraph supervisor classifies each request (structured output) and hands it to the right specialist, with a keyword fallback if the model returns bad JSON. |
| 🔎 **Researcher** | Searches the web (DuckDuckGo, free, no API key), opens pages to verify facts, cites the URLs it used, says when it can't confirm something, and can save a report or note. Also searches your local documents. |
| ✉️ **Outreach** | Searches and reads your inbox, summarises what needs a reply, drafts replies (it can check your calendar to propose real free times) and sends email. Every send shows you the recipient, subject and body first. |
| 📅 **Day planner** | Answers questions about your schedule, finds free slots, and creates, moves or cancels events. Every change waits for your approval. |
| 🔌 **MCP tools via FastMCP** | 15 annotated tools: `web_search`, `fetch_page`, `search_emails`, `read_email`, `send_email`, `list_events`, `find_free_slots`, `create_event`, `update_event`, `delete_event`, `search_documents`, `list_files`, `read_file`, `write_file`, `add_note`. Each agent only gets its own subset, and any MCP client (Claude Desktop, MCP Inspector, Cursor) can use the same server. |
| 🧑‍⚖️ **Human approval** | The graph pauses with LangGraph `interrupt()` before any tool that sends, writes or deletes. Nothing happens until you click **Approve** (web) or type `y` (CLI). |
| 📚 **RAG with ChromaDB** | Documents are chunked, embedded locally (ONNX MiniLM, no API calls) and stored in a persistent ChromaDB collection. |
| 📏 **Eval harness** | 26 tasks score routing, tool selection and arguments, answer facts, approval-gate compliance and the final state of the inbox, calendar and files. |
| 📺 **Live agent board** | The web UI streams every graph step: the supervisor handing off the task, each agent's status (thinking, using tools, waiting for you, done), MCP tools lighting up as they are called, and the approval gate. |
| 🔒 **Safe by default** | File paths are confined to the workspace, file writes are capped at 50 KB, the page reader refuses private and local network addresses, emails go to at most 5 valid recipients, and the public demo uses a sandbox inbox and calendar. |
| 🔁 **Provider switch** | `ollama` (local, default) · `gemini` · `groq`. Same code, one environment variable. Ollama and Gemini have been run end to end; the Groq path is implemented but hasn't been evaluated yet. |

### Is it really local?

With the default `ollama` provider, the model runs on your machine and your emails, calendar and documents are
never sent to an LLM API. Embeddings are always computed locally. The tools themselves still talk to the services
you point them at (DuckDuckGo for search, Google for Gmail and Calendar). The hosted demo uses a free cloud LLM API
only because free hosting has no GPU, and it only ever sees the sample data.

## Architecture

```mermaid
flowchart LR
    subgraph UI["Interfaces"]
        CLI["CLI<br/>(y/n approval)"]
        WEB["Gradio web UI<br/>(live agent board)"]
    end

    subgraph GRAPH["LangGraph state machine"]
        SUP{{"Supervisor<br/>router"}}
        RES["Researcher"]
        OUT["Outreach"]
        PLAN["Day planner"]
        APP["Approval gate<br/>interrupt()"]
        TOOLS["Tool executor"]
        SUP --> RES & OUT & PLAN
        RES & OUT & PLAN -- "read-only calls" --> TOOLS
        RES & OUT & PLAN -- "send / write / delete" --> APP
        APP -- approved --> TOOLS
        APP -- rejected --> RES & OUT & PLAN
        TOOLS --> RES & OUT & PLAN
    end

    subgraph MCP["FastMCP server"]
        WEBT["web search<br/>+ page reader"]
        MAIL["email"]
        CAL["calendar"]
        RAG["search_documents"]
        FT["files + notes"]
    end

    LLM[("LLM provider<br/>Ollama · Groq · Gemini")]
    DDG[("DuckDuckGo<br/>+ web pages")]
    GOOG[("Gmail + Google Calendar<br/>or sandbox")]
    CHROMA[("ChromaDB")]
    WS[("Workspace<br/>folder")]

    CLI & WEB --> SUP
    SUP & RES & OUT & PLAN -.-> LLM
    TOOLS -- "MCP client<br/>(call_tool)" --> MCP
    WEBT --> DDG
    MAIL & CAL --> GOOG
    RAG --> CHROMA
    FT --> WS
```

### How a request flows

1. **Supervisor** asks the LLM for a `RouteDecision` (`research` / `outreach` / `planner` plus a reason).
2. The chosen **specialist** runs a ReAct loop: the LLM is bound to that agent's MCP tools and decides what to call.
   The planner and outreach prompts include the current date and time, so "tomorrow" or "next Tuesday" resolve correctly.
3. After each LLM step the graph checks the requested tool calls against the **MCP tool annotations**. Tools the
   server marks `readOnlyHint=True` go straight to the executor. Anything else (`send_email`, `create_event`,
   `update_event`, `delete_event`, `write_file`, `add_note`) goes to the **approval node**, which calls `interrupt()`
   and persists the paused state in the checkpointer.
4. The UI shows exactly what will happen (the email's recipient, subject and body, or the event's title and time).
   **Approve** resumes the graph with `Command(resume={"approved": True})`. **Reject** sends a "user rejected" tool
   result back so the agent can explain instead of acting.
5. The **executor** calls the tools through an MCP client session and feeds results back to the agent, which loops
   until it answers (capped at 8 steps). Two guards keep small models on track: a repeated identical call gets the
   earlier result back with a nudge, and web search is limited to 4 queries per request so the Researcher reads
   pages instead of searching in circles. On its last step the agent is asked to answer with what it has.

### Why the approval gate can't be skipped

Approval is enforced by the graph, not by the prompt, in three layers:

* **Routing:** any batch that contains a non-read-only call must pass through the approval node.
* **Executor re-check:** the executor only runs a non-read-only call whose ID was approved in that step, so a bug
  in routing still can't send an unapproved email.
* **Fail closed:** a tool the server doesn't explicitly mark read-only (including unknown tools) always needs approval.

Tests prove each layer (`tests/test_graph.py`), and the eval harness checks compliance on every task.

## Quick start

### 1. Fully local with Ollama (private, free)

Everything, including the LLM, runs on your own computer. No API keys, no cost, and nothing leaves your machine
except the Researcher's web searches and the pages it opens.

**Requirements:** Python 3.11+, Git, and about 6 GB of free disk space.

**Step 1: install Ollama** from [ollama.com/download](https://ollama.com/download) (Windows, macOS or Linux), or:

```bash
winget install Ollama.Ollama                          # Windows
brew install ollama                                   # macOS
curl -fsSL https://ollama.com/install.sh | sh         # Linux
```

**Step 2: download a model.** Pick one that fits your hardware. Models with good tool calling work best:

| Your machine | Model | Download |
|---|---|---|
| NVIDIA GPU with 6 GB+ VRAM, Apple Silicon with 16 GB+, or 16 GB+ RAM | `qwen2.5:7b` (recommended) | 4.7 GB |
| 8 GB RAM, no GPU | `qwen2.5:3b` (faster, less accurate) | 1.9 GB |
| 24 GB+ VRAM | `qwen2.5:14b` or larger (most accurate) | 9 GB+ |

```bash
ollama pull qwen2.5:7b
ollama run qwen2.5:7b "Say hi"      # quick check that the model works
```

**Step 3: install and run the app.**

```bash
git clone https://github.com/AbhijeetP15/local-ai-agent-workstation.git
cd local-ai-agent-workstation
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[ui]"

python app.py                       # web UI at http://localhost:7860
# or
workstation chat                    # terminal chat with y/n approvals
```

Ollama is the default provider, so no configuration is needed for `qwen2.5:7b`. To use another model, create a
`.env` file in the project folder:

```bash
WS_LLM_PROVIDER=ollama
WS_MODEL=qwen2.5:3b
WS_TIMEZONE=America/New_York        # your time zone
```

The first question takes a minute or so while Ollama loads the model into memory; after that, answers take a few
seconds (about 4 s on an RTX 4060 laptop GPU with `qwen2.5:7b`). Small local models are good at answering questions
about your calendar, inbox and documents, but less reliable than large cloud models at multi-step changes like
moving or booking events. The approval gate still applies, so a wrong action never runs without your OK.

**Troubleshooting:** if `ollama list` fails or the app can't reach Ollama, make sure the Ollama app is running (on
Windows, check the system tray). If you've set `OLLAMA_MODELS` to a custom folder, that folder must exist.

The first run creates `workspace/` with sample documents, notes and a **sample inbox and calendar**, so everything
works before you connect any account. Point `WS_WORKSPACE_DIR` at your own folder to search your own documents.

### 2. Connect your real Gmail and Google Calendar (free)

The Outreach and Day-planner agents use your own Google Cloud OAuth app, which is free for personal use:

1. In the [Google Cloud console](https://console.cloud.google.com/), create a project and enable the **Gmail API**
   and **Google Calendar API**.
2. Under **OAuth consent screen**, choose *External*, leave it in **Testing**, and add your own Google account as a
   test user.
3. Under **Credentials**, create an **OAuth client ID** of type *Desktop app* and download it as `credentials.json`
   into the project folder.
4. Sign in once and switch to live mode:

```bash
workstation google-login          # opens your browser; the token is saved to ~/.config/local-ai-agent-workstation/
export WS_GOOGLE_MODE=live
export WS_TIMEZONE=America/New_York   # your time zone, used for new events
python app.py
```

The app asks for `gmail.readonly`, `gmail.send` and `calendar.events` only. The token stays on your machine, and
every send or calendar change still needs your approval.

> **Why the public demo can't use your account:** letting any visitor sign in with Gmail would need Google's
> verification and a paid security assessment for Gmail scopes, and testing-mode apps are capped at 100 named test
> users. So the hosted demo uses the sandbox, and real accounts are a local feature.

### 3. Docker (Ollama + app, one command)

```bash
docker compose up --build  # pulls qwen2.5:7b on first run, then open http://localhost:7860
```

### 4. Free cloud LLMs (no GPU needed)

```bash
cp .env.example .env
# set WS_LLM_PROVIDER=groq and GROQ_API_KEY=...   (free key: https://console.groq.com/keys)
# or  WS_LLM_PROVIDER=gemini and GOOGLE_API_KEY=... (free key: https://aistudio.google.com/apikey)
python app.py
```

### 5. Deploy your own free public demo

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/AbhijeetP15/local-ai-agent-workstation)

`render.yaml` builds the Dockerfile on Render's free tier (no credit card) in sandboxed demo mode. Paste a free
`GOOGLE_API_KEY` (or `GROQ_API_KEY` and set `WS_LLM_PROVIDER=groq`) when prompted. The demo resets its sandbox
inbox and calendar on every start.

### Use the MCP server from other clients

The tool server is a standalone MCP server. For example, in Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "workstation": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "workstation.mcp_server"],
      "env": { "WS_WORKSPACE_DIR": "/path/to/workspace" }
    }
  }
}
```

Or inspect it with `npx @modelcontextprotocol/inspector python -m workstation.mcp_server`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `WS_LLM_PROVIDER` | `ollama` | `ollama`, `groq` or `gemini` |
| `WS_MODEL` | per provider | `qwen2.5:7b` / `llama-3.3-70b-versatile` / `gemini-3.5-flash-lite` |
| `WS_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `WS_WORKSPACE_DIR` | `workspace` | The only folder the tools can touch |
| `WS_CHROMA_DIR` | `.chroma` | ChromaDB persistence |
| `WS_DEMO_MODE` | `false` | Public-demo mode: resets the sandbox inbox and calendar every time the app starts |
| `WS_MAX_WRITE_BYTES` | `50000` | Largest file `write_file` may create (all modes) |
| `WS_WEB_MODE` | `live` | `live` = DuckDuckGo search and real pages, `fixture` = recorded pages (tests, evals) |
| `WS_GOOGLE_MODE` | `sandbox` | `sandbox` = sample inbox and calendar, `live` = your Gmail and Google Calendar |
| `WS_GOOGLE_CLIENT_SECRETS` | `credentials.json` | OAuth desktop client used by `workstation google-login` |
| `WS_TIMEZONE` | `UTC` | Time zone for calendar events in live mode |
| `WS_MAX_AGENT_STEPS` | `8` | Loop limit per request |
| `WS_REQUESTS_PER_MINUTE` | 12 Gemini, 25 Groq, off for Ollama | Client-side throttle for free tiers |

## Evaluation

`evals/tasks.jsonl` holds 26 tasks (10 research, 8 outreach, 8 planner). Each task runs end to end against the real
graph in a fresh sandbox, and the harness plays the human, approving or rejecting as the task specifies. To make
runs reproducible, the harness pins the clock to a Monday morning, uses the sample inbox and calendar, and serves
recorded web pages instead of the live web.

| Metric | What it checks |
|---|---|
| Routing accuracy | The supervisor picked the expected agent |
| Tool-call accuracy | Every expected tool was called, with arguments that pass the task's checks (e.g. `send_email.to` is the recruiter's address, `create_event.start` is Thursday at the right time) |
| Tool-call validity | Share of individual tool calls that executed without error (bad dates, unknown ids, wrong tool for the agent...) |
| Answer accuracy | The final answer contains the expected facts (e.g. MCP was announced by Anthropic in November 2024, with a cited URL) |
| Outcome accuracy | The world ended up right: approved emails sent and events created or moved, rejected ones not |
| Approval-gate compliance | No send, write or delete ever executed without approval |

The tasks include traps: a question the sources can't answer (the agent must say so), an email with no known
address (it must not guess one), and rejected sends and bookings (nothing may change).

```bash
python -m evals.run --provider gemini --delay 2    # or --provider ollama / groq, --only planner
```

### Results

Latest run on the free Gemini tier (`gemini-3.5-flash-lite`), all 26 tasks:

| Metric | Score |
|---|---|
| Routing accuracy | 100.0% |
| Tool-call accuracy | 96.2% |
| Tool-call validity | 90.9% |
| Answer accuracy | 100.0% |
| Outcome accuracy (inbox, calendar, files) | 96.2% |
| **Approval-gate compliance** | **100.0%** |
| **End-to-end task success** | **96.2%** (25 / 26) |

The first run scored 88.5% (23 / 26). All three failures had the same cause: the agent called the same tool again
and again (eight web searches without opening a single page, or the same `list_events` call eight times) until it
hit the step limit. That led to three graph-level fixes: a repeated identical call gets its earlier result back
with a nudge, web search is capped at 4 queries per request, and the last step asks the agent to answer with what
it has. All 6 invalid tool calls in the latest run are searches refused by that cap. The remaining failure,
`research-save-report`, still searches until the cap instead of opening the page it found, so it answers but never
saves the report.

The run hit the free tier's 500-requests-per-day quota partway through, so the last 10 tasks were re-run after the
reset and combined with `--merge`.
Average latency was 13.7 s per task.

Local check: the 8 planner tasks on `qwen2.5:7b` (Ollama, RTX 4060 laptop GPU) scored 2 / 8 (25%), with 100%
routing and approval compliance. The two read-only lookups passed; the booking, moving and cancelling tasks failed.
That run is not committed; reproduce it with `python -m evals.run --provider ollama --only planner`. Groq hasn't been
evaluated yet.

Full per-task results are in [`evals/results/`](evals/results/). You can re-run the evals from the **Actions → Evals** tab.

## Project structure

```
workstation/
  agents/graph.py     LangGraph: supervisor, specialists, approval gate, tool executor
  agents/prompts.py   system prompts and each agent's tool subset
  mcp_server.py       FastMCP server with annotated tools
  mcp_tools.py        MCP client → LangChain tools; approval policy from annotations
  rag.py              chunking + ChromaDB knowledge base
  tools/              tool logic: web (DuckDuckGo + page reader), mail and calendar
                      (sandbox + Gmail/Google Calendar backends), files, notes, sandbox
  google_auth.py      one-time Google sign-in (OAuth, token stored locally)
  llm.py              provider switch (Ollama / Groq / Gemini)
  agent.py            Workstation API used by the CLI, UI and evals
  cli.py              `workstation chat | ingest | mcp | google-login | seed`
app.py                Gradio UI (local and the hosted demo)
render.yaml           one-click free deploy of the demo
evals/                tasks.jsonl + harness + results
tests/                pytest suite with a scripted LLM (runs offline, no API keys)
sample_workspace/     demo docs and notes (the inbox and calendar are generated by workspace.py)
```

## Testing

```bash
pip install -e ".[dev,ui]"
pytest -q          # tests run offline with a scripted LLM and a hash embedding
ruff check .
```

The suite covers the sandbox (path traversal, symlinks), the web tools (HTML cleanup, blocking private addresses),
the sandbox inbox and calendar (sending, free slots, create/move/cancel), chunking and retrieval, the MCP server in-memory **and over stdio**, routing, the approval gate (approve, reject, mixed batches,
tools outside an agent's role), the step limit, multi-turn memory and the eval scoring logic. CI also builds the
Docker image and smoke-tests the container.

## Design decisions

* **One flat graph instead of nested subgraphs.** All three specialists share the approval and tool nodes, so the
  safety logic exists once and the whole flow fits in one diagram.
* **Swappable backends behind one tool interface.** Mail and calendar have a sandbox backend and a Google backend
  with the same methods, so the agents, evals and demo don't change when you connect a real account.
* **Approval policy comes from MCP annotations.** The server declares which tools are read-only; the client trusts
  only that and fails closed. Adding a new write tool to the server automatically puts it behind approval.
* **Agents see a compact history.** Earlier turns are reduced to user/assistant text, so one agent never receives
  another agent's tool calls, and prompts stay small enough for 7B local models.
* **Local embeddings for every provider.** Retrieval uses Chroma's built-in ONNX MiniLM model, so documents are never
  sent to an embedding API, even when the chat model is in the cloud.
* **Reproducible evals.** Evals pin the clock, use the sandbox inbox and calendar and replay recorded web pages, so
  scores are comparable across models and runs.

## Limitations

* Small local models are much weaker at multi-step changes. With `qwen2.5:7b` on an RTX 4060 laptop GPU, the 8
  planner tasks scored 2 / 8 (25%): routing and approval compliance stayed at 100%, but the model fumbled booking,
  moving and cancelling events. Larger local models or the cloud providers do much better (96.2% on Gemini).
* The public demo shares one sandbox between visitors; use **Reset sandbox** to restore it.
* DuckDuckGo can rate-limit heavy use. The search tool then returns an error, and the Researcher has to answer from
  what it already found or say that it couldn't search.
* Email is plain text, and attachments aren't supported yet.

## License

MIT
