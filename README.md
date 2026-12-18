# AMOS — Agentic Multi-Agent Orchestration System

AMOS is a local AI agent workspace with task execution, workflow planning, tools, memory, and configurable LLM providers.

## Local setup

### Windows

Requirements: Python 3.10+ and an internet connection for the first dependency install. Node.js is not required.

1. Run `start.bat` from the repository folder.
2. The launcher creates `ambos_backend\venv`, installs the backend dependencies, starts the API on loopback, waits for `/health`, and opens the UI.
3. Open `http://127.0.0.1:8000` if the browser did not open automatically.
4. Run `stop.bat` to stop the backend started by AMOS.

### Linux/macOS

Run `./start.sh`; AMOS starts locally at `http://127.0.0.1:8000`.

### LLM setup

AMOS defaults to local Ollama at `http://localhost:11434/v1` with model `qwen3:8b`. Install and start Ollama and make the model available, or choose **LLM Providers** in the UI.

**Supported providers (with free-tier access):**
| Provider | Free Tier | API Key Required |
|----------|-----------|------------------|
| Ollama | Local | No |
| Amazon Bedrock | Yes | No (AWS credentials) |
| Groq | Yes | Yes |
| DeepSeek | Yes | Yes |
| Anthropic | Yes | Yes |
| OpenRouter | Yes | Yes |
| NVIDIA NIM | Yes | Yes |
| OpenAI | Limited | Yes |
| SenseNova | Yes | Yes |
| Custom OpenAI-compatible | - | Yes |

#### Environment Variables

For environment-based provider configuration:

```env
LLM_PROVIDER=ollama        # Default: ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen3:8b
API_KEY=your-provider-key  # For non-Ollama, non-Bedrock providers
```

For Bedrock with AWS credentials:
```env
LLM_PROVIDER=bedrock
AWS_ACCESS_KEY_ID=your-key
AWS_SECRET_ACCESS_KEY=your-secret
# OR use AWS_BEARER_TOKEN_BEDROCK for bearer token auth
```

#### Available Providers

| Provider | Default Model | Notes |
|----------|---------------|-------|
| ollama | qwen3:8b | Local, no key needed |
| bedrock | openai.gpt-oss-120b-1:0 | AWS credentials via env vars |
| groq | llama-3.3-70b-versatile | Free tier available |
| deepseek | deepseek-chat | Free tier available |
| anthropic | claude-sonnet-4-5 | Free tier available |
| openrouter | openai/gpt-4.1-mini | Routes through OpenRouter |
| nvidia-nim | meta/llama-3.3-70b-instruct | Free tier available |
| openai | gpt-4.1-mini | OpenAI API |
| sensenova | SenseNova-V6-Pro | Chinese providers |
| openai-compatible | - | Custom endpoints |

Set `LLM_PROVIDER` and provide `API_KEY` for most providers. Select **LLM Providers** in the UI to configure and test connections.

## UI capabilities

- **Chat / Build workspace:** use text-only Chat mode for questions and follow-ups, or Build mode for tool-enabled project work. Assistant text streams live over SSE. Conversations reopen from the sidebar and the latest one is restored after a page reload. Chat-only turns do not create project workspaces; Build turns in the same conversation reuse its workspace unless you select an existing project folder.
- **Overview:** task, memory, and backend status.
- **Tasks:** inspect and manage task status, events, workflow plans, and generated artifacts.
- **Skills:** lists tools actually registered in the current runtime.
- **Memory:** inspect, search, and add memories and documents.
- **LLM Providers:** add, edit, test, choose a default, and delete provider configurations. Keys are never returned through the API or stored in browser storage.
- **Credentials:** see whether each provider, integration, or MCP server has a saved credential; secret values are never displayed again.
- **Integrations:** connect GitHub, Slack bot tokens or webhooks, Notion, Vercel, Google Calendar, Resend, Tavily, and custom APIs. Each saved account is exposed as a Build-task tool.
- **MCP Servers:** configure local stdio or remote Streamable HTTP/SSE servers, store an optional token, test discovery, and enable the server for Build tasks.
- **Execution:** set the maximum agent turns, rate-limit retries, fallback provider timeout, and maximum concurrent tasks. Tasks beyond the limit are rejected rather than queued.
- **Long-running commands:** the shell tool can start servers and watchers with `background=true`, returning a PID so the Build task can continue. Agents should verify the service is ready before reporting success.
- **Agent interoperability:** A2A is intentionally not implemented in this local-first release.
- **Permissions:** select the shell command policy and independently enable saved integrations or MCP servers for Build tasks. The local UI does not provide interactive tool-approval prompts; connected services still use the permissions granted to their own credentials.
- **Storage:** choose the root folder for conversation workspaces. Separate Build conversations get separate workspaces; follow-up Build turns reuse the same one. A project folder selected in Build mode is still used directly.

Integration credentials are loaded by the backend only when their agent tool runs. Standard service base URLs and authentication headers are preset; custom APIs need a base URL and can use a custom authorization header/prefix.

## Development

Install the backend in its virtual environment:

```powershell
cd ambos_backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -e .
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The static UI is served by FastAPI; there is no separate frontend development server. API documentation is available at `http://127.0.0.1:8000/api/v1/docs`.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Backend and database health |
| `/api/v1/tasks` | GET, POST | List and create tasks |
| `/api/v1/tasks/{id}` | GET | Task status and result |
| `/api/v1/skills` | GET | Registered runtime tools |
| `/api/v1/memory` | GET, POST | List and create memories |
| `/api/v1/settings/providers` | GET, POST | List and add LLM providers |
| `/api/v1/settings/integrations` | GET, POST | List and add integration records |
| `/api/v1/settings/mcp-servers` | GET, POST | List and add MCP server configurations |
| `/api/v1/settings/app` | GET, PUT | Read and update execution, permission, and workspace settings |

## Local security boundary

The built-in launcher binds to `127.0.0.1` and is intended for a single local user. It does not provide authentication or HTTPS and must not be exposed to a network or used as a remote multi-user deployment. Provider, integration, and MCP secrets are stored through the OS keyring, separately from SQLite configuration metadata. Rotate any credentials that were previously committed or copied into documentation.

Tasks left pending or running when AMOS restarts are marked failed with an interruption reason; they are not automatically resumed.

## Project layout

- `ambos_backend/` — FastAPI API, task orchestration, credential management, and SQLite-backed settings.
- `ambos_frontend/index.html` — local web UI served by FastAPI.
- `agent/`, `client/`, `config/`, `tools/` — agent runtime and tools.
- `start.bat`, `start.sh`, `stop.bat` — local launch and stop helpers.

## Running Tests

```bash
python -m pytest tests/ -v --ignore=tests/test_e2e_api.py --ignore=tests/test_multi_agent.py --ignore=tests/test_task_recovery.py
```

Tests requiring a running server (e2e_api) should be run with the server started:
```bash
python -m uvicorn ambos_backend.main:app --host 127.0.0.1 --port 8000
```