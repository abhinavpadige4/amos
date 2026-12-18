# AMOS Architecture

## Project Structure

```
ai-coding-agent/                # Repository root
├── ambos_backend/              # Python FastAPI backend
│   ├── main.py                  # Application entry point, routes, static file serving
│   ├── api.py                   # Task management endpoints
│   ├── task_manager.py          # Task/TaskEvent models, repository pattern, SQLite persistence
│   ├── database.py              # SQLite engine setup, session management
│   ├── credential_manager.py    # ProviderStore for LLM providers, integrations, MCP servers
│   ├── memory_manager.py        # MemoryRepository: working/episodic/semantic/procedural memories
│   ├── artifact_manager.py      # Tracks generated/modified files as artifacts per task
│   ├── orchestration/           # LangGraph workflow implementation
│   │   ├── workflow.py          # StateGraph builder: Supervisor → Planner → Executor → Validator
│   │   ├── supervisor.py        # Route decisions: clarify, planner, executor
│   │   ├── planner.py           # Task decomposition into execution plans
│   │   ├── executor.py          # Tool execution loop
│   │   ├── validator.py       # Validate execution outcomes, retries on failure
│   │   ├── state.py           # AMOSState type definitions
│   ├── memory_routes.py       # REST APIs for memory CRUD, search, document ingestion
│   ├── settings_routes.py     # Provider/Integration/MCP server CRUD, connection testing
│   ├── email_routes.py        # Email sending endpoints
│   ├── google_oauth.py        # Google OAuth credential encoding/decoding
│   └── pyproject.toml         # Python dependencies
├── ambos_frontend/             # Bundled SPA (single HTML file)
│   └── index.html               # ~5000 line HTML with inline CSS/JS
├── agent/                      # Core agent runtime & tools
│   └── agent/
│       ├── agent.py             # Main Agent class with tool registry
│       ├── events.py            # AgentEvent types
│       └── tools/               # Built-in and MCP tools
├── client/                     # LLM client & integration tools
├── tools/                      # Executable tools for agents
├── config/                     # Configuration management
├── hooks/                      # Pre/post-execution hooks
├── safety/                     # Safety & approval system
├── prompts/                    # Prompt templates
├── tests/                      # Test suite
├── docs/                       # Documentation
├── start.bat / start.sh       # Launch scripts
└── README.md                  # Documentation
```

## Architecture Overview

AMOS is a local-first AI agent orchestration system with:

### Core Components

1. **FastAPI Backend** (`ambos_backend/`)
   - Serves REST API on `http://127.0.0.1:8000`
   - Serves bundled frontend at `/`
   - SQLite database at `data/amos.db`

2. **LangGraph Orchestrated Workflow**
   - **Supervisor**: Routes to clarify/planner/executor based on request analysis
   - **Planner**: Decomposes tasks into step-by-step execution plans
   - **Executor**: Runs agent with tool usage loop
   - **Validator**: Checks execution outcomes, retries on failure

3. **Memory System (Stage 6)**
   - Working, Episodic, Semantic, Procedural memory types
   - RAG vector embeddings for semantic search
   - Automatic extraction from completed tasks

4. **Bundled SPA Frontend**
   - Single `index.html` (~5000 lines) with inline CSS/JS
   - SSE streaming for real-time event updates

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Frontend (index.html) |
| GET | `/health` | Health check with database/workspace status |
| GET | `/app/*` | Static frontend files |
| GET | `/api/v1/config` | Application configuration |
| POST | `/api/v1/tasks` | Create new task |
| GET | `/api/v1/tasks` | List tasks |
| GET | `/api/v1/tasks/{id}` | Get specific task |
| GET | `/api/v1/tasks/{id}/events` | Get task events |
| GET | `/api/v1/tasks/{id}/stream` | SSE stream for events |
| POST | `/api/v1/tasks/{id}/stop` | Stop a running task |
| GET | `/api/v1/skills` | List registered tools |
| GET | `/api/v1/memory` | List memories |
| POST | `/api/v1/memory` | Create memory |
| GET | `/api/v1/memory/search` | Search memories |

## LLM Provider Support

| Provider | Protocol | Free Tier | Key Required |
|----------|----------|-----------|--------------|
| Ollama | OpenAI-compatible | Local | No |
| Amazon Bedrock | OpenAI-compatible | Yes | No (AWS creds) |
| Groq | OpenAI-compatible | Yes | Yes |
| DeepSeek | OpenAI-compatible | Yes | Yes |
| Anthropic | Anthropic-messages | Yes | Yes |
| OpenRouter | OpenAI-compatible | Yes | Yes |
| NVIDIA NIM | OpenAI-compatible | Yes | Yes |
| OpenAI | OpenAI | Limited | Yes |
| SenseNova | OpenAI-compatible | Yes | Yes |
| Custom | OpenAI-compatible | - | Yes |

Configure via `LLM_PROVIDER` and `API_KEY` environment variables, or through the UI's LLM Providers section.