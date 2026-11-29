"""Checks the request we send to Claude, without calling the API."""

import asyncio
import json
from types import SimpleNamespace

from server import director as director_mod
from server.director import DIRECTOR_SCHEMA, Director, StoryState


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def make_director(response):
    d = Director.__new__(Director)
    msgs = FakeMessages(response)
    d._client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return d, msgs


def payload(**over):
    base = {
        "is_story": True, "new_moment": True, "scene": "A bunny in a meadow.", "caption": "Hop hop!",
        "setting": "a meadow", "characters": [{"name": "Pip", "look": "small white bunny"}],
        "story_so_far": "Pip went outside.",
    }
    base.update(over)
    return base


def test_request_shape_and_parse():
    resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(payload()))])
    d, msgs = make_director(resp)
    state = StoryState(characters=[{"name": "Pip", "look": "small white bunny"}])
    decision = asyncio.run(d.decide(state, "Pip hopped into the meadow"))

    assert decision.scene == "A bunny in a meadow." and decision.new_moment
    k = msgs.kwargs
    assert k["model"] == "claude-opus-5-5"
    assert k["output_config"]["format"] == {"type": "json_schema", "schema": DIRECTOR_SCHEMA}
    assert k["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in k["betas"]
    assert "thinking" not in k
    user = k["messages"][0]["content"]
    assert "Pip hopped into the meadow" in user and "small white bunny" in user


def test_refusal_and_bad_json_return_none():
    d, _ = make_director(SimpleNamespace(stop_reason="refusal", stop_details=None, content=[]))
    assert asyncio.run(d.decide(StoryState(), "x")) is None
    d, _ = make_director(SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="{oops")]))
    assert asyncio.run(d.decide(StoryState(), "x")) is None
