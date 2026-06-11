# 🩺 Self-Healing Agent Hub

A production-grade [Streamlit](https://streamlit.io) application demonstrating **self-healing LLM agents** using the [Agno](https://agno.so) framework. The app showcases 14 real-world scenarios where tool-calling agents detect invalid parameters, raise `RetryAgentRun`, and automatically retry with corrected inputs — **no human intervention required**.

<img width="1741" height="2227" alt="screencapture-localhost-8501-2026-06-12-00_00_48" src="https://github.com/user-attachments/assets/0d351468-7d65-4f88-aad2-73ac99b3b133" />

## How It Works

1. You configure an LLM provider (Ollama, OpenAI, or any OpenAI-compatible endpoint) in the sidebar
2. You pick a scenario — payments, scheduling, server provisioning, email validation, and 10 more
3. The agent calls its tool with the exact values you provide (even if wrong)
4. The tool raises `RetryAgentRun` with details on what to fix
5. The agent re-thinks and retries with corrected parameters
6. A full **self-healing timeline** visualises every step: tool call → error → retry → success

## Architecture

```
User Prompt
    │
    ▼
┌─────────────────────┐
│  Agno Agent         │
│  - LLM (Ollama/     │
│    OpenAI/etc.)     │
│  - Tool instructions │
│  - Retry loop       │
└──────┬──────────────┘
       │ Tool call (may be wrong)
       ▼
┌─────────────────────┐
│  Tool Function      │
│  - Validates params │
│  - Raises           │
│    RetryAgentRun    │
│    if invalid       │
└──────┬──────────────┘
       │ Error message
       ▼
Agent corrects & retries  ──▶  Success!
```

## Technologies

- **[Streamlit](https://streamlit.io)** — UI framework
- **[Agno](https://agno.so)** — Agent framework with built-in `RetryAgentRun` support
- **[Plotly](https://plotly.com)** — Interactive charts (self-healing timeline, history)
- **[Pandas](https://pandas.pydata.org)** — Run history aggregation
- **[Pydantic](https://docs.pydantic.dev)** — Backend data validation (note: tools use `Any` annotations to let the function body be the sole validator)

## Use Cases

| Category | Use Cases |
|---|---|
| 💰 Financial | Payment processing, credit card validation |
| 📅 Scheduling | Appointment booking, timezone conversion |
| 🖥️ DevOps | Server provisioning, URL health check |
| 📧 Communication | Email validation, phone number formatting |
| 📊 Data | Database queries, data import, address validation |
| 🌍 Geospatial/Logistics/Security/Utilities | Inventory management, unit conversion, content sanitisation, geo encoding |

## Getting Started

```bash
git clone <repo-url>
cd self-healing-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# With Ollama (ensure it's running)
streamlit run app.py

# Or with LM Studio / any OpenAI-compatible server
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

### Configuration

In the sidebar:
- **Provider**: Ollama (default), OpenAI, or OpenAI-compatible
- **Base URL**: defaults to `http://localhost:11434/v1`
- **API Key**: required for OpenAI; can be any value for Ollama
- **Model**: e.g. `llama3.2` (Ollama) / `gpt-4o` (OpenAI)
- **Temperature**: lower = more deterministic, higher = more creative mistakes
- **Max Retries**: how many times the agent can retry before giving up

> **Important**: Your model must support function/tool calling. Test with the **Test Connection** button.

## Project Structure

```
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Key Implementation Details

### Why `Any` parameter types?

Pydantic validates annotated parameters **before** the function body runs. If a parameter is typed `Annotated[int, ...]` and the model passes a float like `100.5`, Pydantic rejects it before `RetryAgentRun` can be raised. All tool parameters use `Any` so the function body is the **sole validator** — this guarantees the self-healing cycle always fires.

### The Agent Preamble

The agent is instructed to pass **exact** user-provided values on the first call without any transformation. This forces the model to make mistakes naturally, triggering the `RetryAgentRun` → correction → retry loop that demonstrates self-healing.
