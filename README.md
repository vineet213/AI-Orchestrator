# AI-Orchestrator

[![View as a city](https://vineet213.github.io/Repocity/badge.svg)](https://vineet213.github.io/Repocity/#/vineet213/AI-Orchestrator)

Describe a change. A local model plans it, writes it, and has to prove it works before anything is committed.

<img src="./docs/demo.svg" width="100%" alt="Terminal recording: the model writes a bug, the tests catch it, it fixes the bug, and each step is committed.">

```bash
orchestrator "let me tick off todos"
```

It runs on your own machine with [Ollama](https://ollama.com). No account, no API key, and your code stays with you.

## Install

You need [Git](https://git-scm.com), Python 3.10 or newer, and [Ollama](https://ollama.com) with a coding model:

```bash
ollama pull qwen2.5-coder:7b
pip install git+https://github.com/vineet213/AI-Orchestrator
```

Then go to any project and check that everything is ready. If something is missing, it tells you how to fix it.

```bash
cd my-project
orchestrator doctor
```

## Use

```bash
orchestrator "add a search box to the notes page"
```

1. **You see the plan first.** Press Enter to start, or edit it.
2. **Each step is written, tested and reviewed.** If your tests fail, the error goes back to the model and it tries again.
3. **You decide what to keep.** All of it happens on a separate branch.

```bash
orchestrator accept     # merge it into your branch
orchestrator discard    # throw it away
```

| Command | What it does |
| --- | --- |
| `orchestrator resume` | Carry on after Ctrl-C, a crash or a stop, with the same options |
| `orchestrator show` | See each step, its attempts and what went wrong |
| `orchestrator history` | List past runs |
| `orchestrator doctor` | Check your setup |
| `orchestrator init` | Create a settings file (optional) |

Useful flags: `--yes` skips the questions, `--plan-only` stops after the plan, `--check "npm run lint"` adds your own test command, and `--model` picks a model.

## Why you can trust it with your code

- It won't start if you have uncommitted work, and your branch doesn't change until you run `accept`.
- Failing tests always outrank the model's opinion of its own code, and a skipped or failed step is never reported as done.
- Only files the model changed are committed. If a step is skipped or a run discarded, the leftovers go into a Git stash and it tells you how to get them back.
- `.env` files, keys and credentials are never shown to the model, changed by it or committed.
- Changes stay inside your project folder.

It runs your project's own tests once you approve the plan, so only approve plans in projects whose code you trust. If your tests print a secret, the model will see it.

## How it works

```mermaid
flowchart LR
    T[Your task] --> P[Planner]
    P --> A{You approve}
    A --> C[Coder]
    C --> K[Tests and checks]
    K -- fail --> C
    K -- pass --> R[Reviewer]
    R -- not right --> C
    R -- good --> G[Commit]
    G --> N[Next step]
```

There are two coders. If [OpenCode](https://opencode.ai) is installed, it's used automatically with your local model. Otherwise a built-in coder does the job, and it's often the better choice for small models. Force it with `--coder builtin`.

The design and the rules it follows are in [docs/DESIGN.md](docs/DESIGN.md).

## Settings

None are required. To change something, put it in `.orchestrator.yaml` in your project:

```yaml
model: qwen2.5-coder:14b
checks:
  - npm test
  - npm run lint
max_attempts: 4
```

To use another OpenAI-compatible service for one role, add it to your user settings file, not the project's (`~/.config/orchestrator/config.yaml`, or `%APPDATA%\orchestrator\config.yaml` on Windows). Your code is then sent to that service.

```yaml
providers:
  openrouter:
    type: openai
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
roles:
  reviewer: { provider: openrouter, model: your-model-name }
```

## Limits

- Small local models are good at small, clear tasks. "Add a dark mode toggle to the settings page" works better than "redesign my app".
- Projects without tests only get a syntax check and the model's own review, so read the changes before accepting.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The end-to-end tests run the real program, Git and pytest against a scripted model. They also run the real OpenCode if it's installed.
