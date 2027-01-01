# gcp-test-agent-core

Shared core package providing the [Google ADK](https://google.github.io/adk-docs/)
root agent, deterministic tools, and base settings reused by the thin deployment
repositories:

- `gcp-test-agent-cloud-run` — FastAPI / Cloud Run containerized HTTP service
- `gcp-test-agent-runtime` — Vertex AI Agent Engine deployment wrapper

## Structure

```
gcp-test-agent-core/
├── gcp_test_agent_core/
│   ├── models/
│   │   ├── settings.py   # CoreSettings (Vertex AI flag, location, model name)
│   │   └── tools.py      # ServiceStatus schema
│   ├── agent.py          # create_agent() factory and default root_agent
│   └── tools.py          # Deterministic tools: get_utc_time, check_service_status
├── tests/
│   └── test_core.py      # Offline unit tests (no GCP credentials needed)
├── pyproject.toml        # Hatchling package metadata & dependencies
├── .env.example
└── README.md
```

## Installation

From GitHub:

```bash
pip install "gcp-test-agent-core @ git+https://github.com/santosdanilo/gcp-test-agent-core.git@main"
```

In the shared `uv` workspace (`AI Learning/`):

```bash
uv sync --all-packages
```

## Configuration

Copy `.env.example` to `.env` if running locally, or set environment variables directly:

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_GENAI_USE_VERTEXAI` | `TRUE` | Use Vertex AI backend for Gemini models |
| `GOOGLE_CLOUD_LOCATION` | `global` | Vertex AI location for model calls |
| `MODEL_NAME` | `gemini-3-flash-preview` | ADK model ID (Gemini or LiteLLM `provider/model`) |

## Model configuration (Gemini / LiteLLM)

| Value | Provider |
|---|---|
| `gemini-3-flash-preview` | Vertex AI / Gemini (default) |
| `litellm:gpt-4o-mini` | LiteLLM (any supported provider) |
| `openai/gpt-4o-mini` | LiteLLM via `provider/model` auto-resolution |

LiteLLM names require the optional extra:

```bash
pip install "gcp-test-agent-core[litellm]"
```

## Running tests

```bash
uv run pytest -v
```

All tests run 100% offline with no GCP credentials or network access.
