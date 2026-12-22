from __future__ import annotations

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
