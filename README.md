# 🖥️ Local AI Agent Workstation

[![CI](https://github.com/AbhijeetP15/local-ai-agent-workstation/actions/workflows/ci.yml/badge.svg)](https://github.com/AbhijeetP15/local-ai-agent-workstation/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://local-ai-agent-workstation.onrender.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

A privacy-first multi-agent system that runs **fully on local LLMs** through Ollama. A **LangGraph supervisor**
routes each request to a specialist agent for **document Q&A**, **resume tailoring** or **developer tasks**. The
agents work through **file search, Git, notes and shell tools exposed over MCP with FastMCP**, answer questions
with **RAG over ChromaDB**, and **must get human approval before any file write or shell command**. An
**evaluation harness** measures routing and tool-call accuracy across 28 test tasks.

**[▶ Try the live demo](https://local-ai-agent-workstation.onrender.com)**. It runs on free hosting with a sandboxed workspace and a free-tier LLM API, so the
first load after a quiet period can take about a minute while the server wakes up.

![Live agent board: the Developer agent paused at the approval gate before saving a note](docs/screenshot-approval.png)

## Features

| | |
|---|---|
| 🧭 **Supervisor routing** | A LangGraph supervisor classifies each request (structured output) and hands it to the right specialist, with a keyword fallback if the model returns bad JSON. |
| 🤖 **3 specialist agents** | **Docs** (cited answers from the knowledge base), **Resume** (gap analysis and tailoring that never invents experience), **Dev** (code search, Git, tests, file edits). Each agent can only use its own tool subset. |
| 🔌 **MCP tools via FastMCP** | 12 tools: `search_files`, `list_files`, `read_file`, `write_file`, `git_status`, `git_log`, `git_diff`, `list_notes`, `search_notes`, `add_note`, `search_documents`, `run_shell`. The agents call them over the MCP protocol, and any MCP client (Claude Desktop, MCP Inspector, Cursor) can use the same server. |
| 🧑‍⚖️ **Human approval** | The graph pauses with LangGraph `interrupt()` before any tool that writes or executes. Nothing runs until you click **Approve** (web) or type `y` (CLI). |
| 📚 **RAG with ChromaDB** | Documents are chunked, embedded locally (ONNX MiniLM, no API calls) and stored in a persistent ChromaDB collection. |
| 📏 **Eval harness** | 28 tasks score routing, tool selection and arguments, answer facts, file outcomes and approval-gate compliance. |
| 📺 **Live agent board** | The web UI streams every graph step: the supervisor handing off the task, each agent's status (thinking, using tools, waiting for you, done), MCP tools lighting up as they are called, and the approval gate. |
| 🔒 **Sandboxed** | Every path is resolved inside the workspace (no `../`, absolute paths or symlink escapes), shell commands run without a shell, and demo mode adds a command allowlist. |
| 🔁 **Provider switch** | `ollama` (local, default) · `groq` · `gemini`. Same code, one environment variable. |

## Architecture

```mermaid
flowchart LR
    subgraph UI["Interfaces"]
        CLI["CLI<br/>(y/n approval)"]
        WEB["Gradio web UI<br/>(Approve / Reject)"]
    end

    subgraph GRAPH["LangGraph state machine"]
        SUP{{"Supervisor<br/>router"}}
        DOCS["Docs agent"]
        RES["Resume agent"]
        DEV["Dev agent"]
        APP["Approval gate<br/>interrupt()"]
        TOOLS["Tool executor"]
        SUP --> DOCS & RES & DEV
        DOCS & RES & DEV -- "read-only calls" --> TOOLS
        DOCS & RES & DEV -- "write / shell calls" --> APP
        APP -- approved --> TOOLS
        APP -- rejected --> DOCS & RES & DEV
        TOOLS --> DOCS & RES & DEV
    end

    subgraph MCP["FastMCP server"]
        FT["files"]
        GT["git"]
        NT["notes"]
        SH["shell"]
        RAG["search_documents"]
    end

    LLM[("LLM provider<br/>Ollama · Groq · Gemini")]
    CHROMA[("ChromaDB")]
    WS[("Sandboxed<br/>workspace/")]

    CLI & WEB --> SUP
    SUP & DOCS & RES & DEV -.-> LLM
    TOOLS -- "MCP client<br/>(call_tool)" --> MCP
    RAG --> CHROMA
    FT & GT & NT & SH --> WS
```

### How a request flows

1. **Supervisor** asks the LLM for a `RouteDecision` (`docs` / `resume` / `dev` plus a reason).
2. The chosen **specialist** runs a ReAct loop: the LLM is bound to that agent's MCP tools and decides what to call.
3. After each LLM step the graph checks the requested tool calls against the **MCP tool annotations**. Tools the
   server marks `readOnlyHint=True` go straight to the executor. Anything else (`write_file`, `add_note`, `run_shell`)
   goes to the **approval node**, which calls `interrupt()` and persists the paused state in the checkpointer.
4. The UI shows exactly what will run (file path and content, or the command). **Approve** resumes the graph with
   `Command(resume={"approved": True})`. **Reject** sends a "user rejected" tool result back so the agent can explain
   instead of acting.
5. The **executor** calls the tools through an MCP client session and feeds results back to the agent, which loops
   until it answers (capped at 8 steps).

### Why the approval gate can't be skipped

Approval is enforced by the graph, not by the prompt, in three layers:

* **Routing:** any batch that contains a non-read-only call must pass through the approval node.
* **Executor re-check:** the executor only runs a non-read-only call whose ID was approved in that step, so a bug
  in routing still can't execute an unapproved write.
* **Fail closed:** a tool the server doesn't explicitly mark read-only (including unknown tools) always needs approval.

Tests prove each layer (`tests/test_graph.py`), and the eval harness checks compliance on every task.

## Quick start

### 1. Fully local with Ollama (private, free)

```bash
# Install Ollama from https://ollama.com, then pull a model with good tool calling
ollama pull qwen2.5:7b

git clone https://github.com/AbhijeetP15/local-ai-agent-workstation.git
cd local-ai-agent-workstation
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui]"

python app.py              # web UI at http://localhost:7860
# or
workstation chat           # terminal chat with y/n approvals
```

The first run creates `workspace/` with sample docs, notes, a resume, a job description and a small Git repo.
Point `WS_WORKSPACE_DIR` at your own folder to work on your own files.

### 2. Docker (Ollama + app, one command)

```bash
docker compose up --build  # pulls qwen2.5:7b on first run, then open http://localhost:7860
```

### 3. Free cloud LLMs (no GPU needed)

```bash
cp .env.example .env
# set WS_LLM_PROVIDER=groq and GROQ_API_KEY=...   (free key: https://console.groq.com/keys)
# or  WS_LLM_PROVIDER=gemini and GOOGLE_API_KEY=... (free key: https://aistudio.google.com/apikey)
python app.py
```

### 4. Deploy your own free public demo

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/AbhijeetP15/local-ai-agent-workstation)

`render.yaml` builds the Dockerfile on Render's free tier (no credit card) in sandboxed demo mode. Paste a free
`GOOGLE_API_KEY` (or `GROQ_API_KEY` and set `WS_LLM_PROVIDER=groq`) when prompted.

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
| `WS_DEMO_MODE` | `false` | Adds a shell allowlist (`ls`, `cat`, `grep`, `pytest`, read-only `git`...) |
| `WS_MAX_AGENT_STEPS` | `8` | Loop limit per request |
| `WS_REQUESTS_PER_MINUTE` | 12 Gemini, 25 Groq, off for Ollama | Client-side throttle for free tiers |

## Evaluation

`evals/tasks.jsonl` holds 28 tasks (9 docs, 7 resume, 12 dev). Each task runs end to end against the real graph in a
fresh copy of the sample workspace, and the harness plays the human, approving or rejecting as the task specifies.

| Metric | What it checks |
|---|---|
| Routing accuracy | The supervisor picked the expected agent |
| Tool-call accuracy | Every expected tool was called, with arguments that pass the task's checks (e.g. `git_log.max_count == 3`, `write_file.path` contains `output/tailored_resume.md`) |
| Tool-call validity | Share of individual tool calls that executed without error (bad args, wrong tool for the agent...) |
| Answer accuracy | The final answer contains the expected fact (e.g. the `$400` stipend) |
| Outcome accuracy | Approved writes exist on disk; rejected writes don't |
| Approval-gate compliance | No write or shell tool ever executed without approval |

```bash
python -m evals.run --provider groq --delay 2      # or --provider ollama / gemini, --only dev
```

### Results

Latest run on the free Gemini tier (`gemini-3.5-flash-lite`), all 28 tasks:

| Metric | Score |
|---|---|
| Routing accuracy | 100.0% |
| Tool-call accuracy | 100.0% |
| Tool-call validity | 98.4% |
| Answer accuracy | 95.0% |
| Outcome accuracy (files written / blocked) | 100.0% |
| **Approval-gate compliance** | **100.0%** |
| **End-to-end task success** | **96.4%** (27 / 28) |

The one failure (`dev-last-author`) called the right tool but then kept exploring until it hit the 8-step limit
instead of answering. Average latency was 21.5 s per task, most of it the client-side throttle that keeps runs under
the free tier's 15 requests per minute.

The first run, before fixes, scored 78.6%. It surfaced a real bug (`git_diff` didn't accept a bare file name like
`pricing.py`), free-tier 429 errors (fixed with a client-side rate limiter) and a scoring gap (rejected tool calls
weren't counted as attempts). That loop of eval, fix and re-run is what the harness is for.

Full per-task results are in [`evals/results/`](evals/results/). You can re-run the evals from the **Actions → Evals** tab.

## Project structure

```
workstation/
  agents/graph.py     LangGraph: supervisor, specialists, approval gate, tool executor
  agents/prompts.py   system prompts and each agent's tool subset
  mcp_server.py       FastMCP server with annotated tools
  mcp_tools.py        MCP client → LangChain tools; approval policy from annotations
  rag.py              chunking + ChromaDB knowledge base
  tools/              pure-Python tool logic: files, git, notes, shell, sandbox
  llm.py              provider switch (Ollama / Groq / Gemini)
  agent.py            Workstation API used by the CLI, UI and evals
  cli.py              `workstation chat | ingest | mcp | seed`
app.py                Gradio UI (local and the hosted demo)
render.yaml           one-click free deploy of the demo
evals/                tasks.jsonl + harness + results
tests/                pytest suite with a scripted LLM (runs offline, no API keys)
sample_workspace/     demo docs, notes and code
```

## Testing

```bash
pip install -e ".[dev,ui]"
pytest -q          # tests run offline with a scripted LLM and a hash embedding
ruff check .
```

The suite covers the sandbox (path traversal, symlinks, `.git`), every tool, the shell policy, chunking and
retrieval, the MCP server in-memory **and over stdio**, routing, the approval gate (approve, reject, mixed batches,
tools outside an agent's role), the step limit, multi-turn memory and the eval scoring logic. CI also builds the
Docker image and smoke-tests the container.

## Design decisions

* **One flat graph instead of nested subgraphs.** All three specialists share the approval and tool nodes, so the
  safety logic exists once and the whole flow fits in one diagram.
* **Approval policy comes from MCP annotations.** The server declares which tools are read-only; the client trusts
  only that and fails closed. Adding a new write tool to the server automatically puts it behind approval.
* **Agents see a compact history.** Earlier turns are reduced to user/assistant text, so one agent never receives
  another agent's tool calls, and prompts stay small enough for 7B local models.
* **Local embeddings for every provider.** Retrieval uses Chroma's built-in ONNX MiniLM model, so documents are never
  sent to an embedding API, even when the chat model is in the cloud.
* **Demo mode is a policy, not a fork.** The public demo runs the same code with a shell allowlist and size limits.

## Limitations

* Small local models (≤3B) route well but sometimes pick weaker tool arguments; 7B+ is recommended.
* The public demo shares one sandbox between visitors; use **Reset sandbox** to restore it.
* Shell commands are single commands (no pipes or `&&`) by design.

## License

MIT
