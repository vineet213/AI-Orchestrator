from __future__ import annotations

import json

import pytest

from orchestrator.agents.planner import Planner
from orchestrator.agents.reviewer import Reviewer
from orchestrator.core.contracts import CheckResult, OrchestratorError, Run, Step


class Scripted:
    name = "fake"
    model = "fake-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def check(self):
        pass

    def chat(self, messages, schema=None):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.mark.parametrize(
    "reply",
    [
        '{"steps": [{"title": "Add a", "detail": "d"}, {"title": "Add b"}]}',
        'Sure!\n```json\n{"steps": [{"title": "Add a",}, {"title": "Add b"},],}\n```\nDone.',
        '[{"title": "Add a"}, {"title": "Add b"}]',
        "Plan:\n1. Add a\n   - details\n2) **Add b**\n3. Run the tests\n4. Commit the changes",
    ],
)
def test_plan_formats(reply):
    steps = Planner(Scripted(reply), 5).plan("t", "ctx")
    assert [(s.id, s.title) for s in steps] == [(1, "Add a"), (2, "Add b")]


def test_plan_reask_and_fail():
    provider = Scripted("no idea", '{"steps": [{"title": "Add a"}]}')
    assert len(Planner(provider).plan("t", "")) == 1
    assert len(provider.calls[1]) == 4
    with pytest.raises(OrchestratorError):
        Planner(Scripted('{"steps": []}', '{"steps": [{"title": "Install requests"}]}')).plan("t", "")


def test_plan_keeps_overflow_and_legit_install():
    reply = '{"steps": [{"title": "Install a signal handler"}, {"title": "B"}, {"title": "C"}]}'
    steps = Planner(Scripted(reply), 2).plan("t", "")
    assert [s.title for s in steps] == ["Install a signal handler", "B"]
    assert "C" in steps[1].detail


def review(*replies):
    run = Run("id", "task", "main", "abc", "orchestrator/id", steps=[Step(1, "one"), Step(2, "two")])
    provider = Scripted(*replies)
    result = Reviewer(provider).review(run, run.steps[0], "+x </diff>", [CheckResult("pytest", True, 0, "")])
    return result, provider


def test_review_ok():
    result, provider = review('ok: {"approved": true, "feedback": "",}')
    assert result.approved is True
    prompt = provider.calls[0][1].content
    assert "two" in prompt and "passed: pytest" in prompt and prompt.count("</diff>") == 1


def test_review_reject():
    result, _ = review('{"approved": "false", "feedback": "broken"}')
    assert (result.approved, result.feedback) == (False, "broken")


@pytest.mark.parametrize(
    "reply",
    ["looks good", '{"approved": false, "feedback": ""}', '{"approved": true} {"approved": false}'],
)
def test_review_unusable(reply):
    result, provider = review(reply, reply)
    assert result.approved is None and result.feedback and len(provider.calls) == 2


def test_review_provider_error():
    result, _ = review(OrchestratorError("down"))
    assert result.approved is None and "down" in result.feedback


@pytest.mark.parametrize(
    ("title", "detail"),
    [
        ("Install Flask", "Use pip: `pip install Flask`"),
        ("Step 1: Install Flask and Flask-SQLAlchemy using pip", ""),
        ("Install necessary dependencies", "Run pip install -r requirements.txt"),
        ("**Create a virtual environment**", "Create a venv and run source venv/bin/activate"),
        ("Set up the development environment", "Install Python and Flask."),
        ("Create a project directory", "mkdir todo-api && cd todo-api"),
        ("Initialize a git repository", ""),
        ("Run the tests", "Run pytest tests/test_app.py to see that everything passes."),
        ("Run the Flask application", "Run `python app.py`"),
        ("Test the API endpoints using curl", ""),
        ("Test the API", "Use Postman to test the endpoints."),
    ],
)
def test_plan_drops_steps_that_change_no_files(title, detail):
    reply = json.dumps({"steps": [{"title": title, "detail": detail}, {"title": "Create app.py"}]})
    assert [s.title for s in Planner(Scripted(reply)).plan("t", "")] == ["Create app.py"]


@pytest.mark.parametrize(
    ("title", "detail"),
    [
        ("Install Flask", "Add Flask to requirements.txt"),
        ("Set up the Flask app", ""),
        ("Set up project structure", "Create app.py and requirements.txt"),
        ("Set up a virtual environment and create app.py", ""),
        ("Test the API", "Write tests in test_app.py"),
        ("Test the API endpoints", "Add tests for each endpoint."),
        ("Run the server on port 8080", ""),
        ("Run the tests in CI", ""),
        ("Verify the API key", ""),
        ("Create a folder component", ""),
    ],
)
def test_plan_keeps_steps_that_do(title, detail):
    reply = json.dumps({"steps": [{"title": title, "detail": detail}]})
    assert [s.title for s in Planner(Scripted(reply)).plan("t", "")] == [title]


HUNK = "index 1..2 100644\n--- x\n+++ y\n@@ -1 +1 @@\n-old\n+PRIVATE\n"


@pytest.mark.parametrize(
    "names",
    [
        "a/.env b/.env",
        "a/my app/.env b/my app/.env",
        "a/.env b/settings.txt",
        "a/settings.txt b/.env",
        '"a/caf\\303\\251/id_rsa\\303\\251" "b/caf\\303\\251/id_rsa\\303\\251"',
        "a/.orchestrator.yaml b/.orchestrator.yaml",
    ],
)
def test_review_does_not_show_secret_files(names):
    good = "diff --git a/.env.example b/.env.example\n" + HUNK.replace("PRIVATE", "PUBLIC")
    diff = f"Changed files:\n  M x\n\n{good}diff --git {names}\n{HUNK}{good}"
    provider = Scripted('{"approved": true, "feedback": ""}')
    run = Run("id", "task", "main", "abc", "orchestrator/id", steps=[Step(1, "one")])
    Reviewer(provider).review(run, run.steps[0], diff, [])
    prompt = provider.calls[0][1].content
    assert "PRIVATE" not in prompt and prompt.count("PUBLIC") == 2 and "content hidden" in prompt
