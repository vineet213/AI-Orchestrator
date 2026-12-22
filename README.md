# 🤖 AI-Orchestrator

A small Python CLI that turns a plain-English coding task into a plan, then hands that plan to a coding agent. A local LLM running on [Ollama](https://ollama.com/) does the planning, and [OpenCode](https://opencode.ai/) does the work.

> **Status:** early and experimental.

## How it works

```mermaid
flowchart LR
    A[Your task] --> B[Planner<br/>local LLM via Ollama]
    B --> C[Numbered steps]
    C --> D[Executor<br/>OpenCode]
    D --> E[Result]
    E --> F[(project_state.json)]
```

1. You type a software task into the CLI.
2. The planner asks the local model for a short, numbered implementation plan.
3. The executor sends the task and the plan to OpenCode.
4. The task, its steps and its status are saved to `project_state.json`.

## Getting started

You need Python 3, a running Ollama server, and the `opencode` command on your PATH.

```bash
git clone https://github.com/vineet213/AI-Orchestrator.git
cd AI-Orchestrator

pip install ollama rich pyyaml requests
ollama pull qwen2.5-coder:7b

python cli.py
```

OpenCode is a coding agent and may change files, so try it in a folder you can safely experiment in.

## Project structure

| Path | What it does |
| --- | --- |
| `cli.py` | Entry point |
| `config/config.yaml` | Project settings and the active provider |
| `orchestrator/core/` | Engine and config loading |
| `orchestrator/agents/planner/` | Turns a task into numbered steps |
| `orchestrator/executors/` | Sends the task and plan to OpenCode |
| `orchestrator/providers/` | LLM provider interface, registry and Ollama provider |
| `orchestrator/connectors/opencode/` | OpenCode command-line and HTTP connectors |
| `orchestrator/memory/` | Saves and loads the last task |

## Adding a provider

Create a class that extends `Provider` with `connect()` and `chat()`, register it in `orchestrator/providers/registry.py`, then set `provider.active` in `config/config.yaml`.
