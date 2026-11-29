import asyncio

import pytest

from server.director import Decision, FakeDirector, StoryState
from server.providers import FakeImageMaker, FakeTranscriber
from server.session import StorySession


def run(coro):
    return asyncio.run(coro)


def collect(session):
    q = session.subscribe()
    events = []

    def drain():
        while not q.empty():
            events.append(q.get_nowait())
        return events

    return drain


def test_audio_to_pictures_end_to_end():
    async def go():
        s = StorySession(FakeTranscriber(), FakeDirector(), FakeImageMaker())
        drain = collect(s)
        for _ in range(3):
            await s.add_audio(b"x" * 2000, "chunk.mp4", "audio/mp4")
            await s.idle()
        return s, drain()

    s, events = run(go())
    assert len(s.transcript) == 3
    assert [e["type"] for e in events].count("transcript") == 3
    pics = [e for e in events if e["type"] == "picture"]
    assert len(pics) == 3
    assert pics[0]["url"] == f"/api/sessions/{s.id}/pictures/1"
    assert s.pictures[0].mime == "image/svg+xml"
    assert events[-1] == {"type": "status", "state": "listening"}


class ScriptedDirector:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = []

    async def decide(self, state, speech):
        self.calls.append(speech)
        await asyncio.sleep(0.01)
        return self.decisions.pop(0)


class SlowImages(FakeImageMaker):
    def __init__(self):
        super().__init__()
        self.prompts = []

    async def make(self, prompt):
        self.prompts.append(prompt)
        await asyncio.sleep(0.05)
        return await super().make(prompt)


def d(scene, new=True, story=True, caption="cap"):
    return Decision(story, new, scene, caption, "a meadow", [{"name": "Pip", "look": "white bunny"}], "summary")


def test_speech_arriving_mid_call_is_batched():
    async def go():
        director = ScriptedDirector([d("one"), d("two")])
        s = StorySession(FakeTranscriber(), director, SlowImages())
        s.add_text("first bit")
        await asyncio.sleep(0)     # let the first director call start
        s.add_text("second bit")   # arrives while the first call is running
        s.add_text("third bit")
        await s.idle()
        return director

    director = run(go())
    assert director.calls == ["first bit", "second bit third bit"]


def test_latest_scene_wins_while_drawing():
    async def go():
        director = ScriptedDirector([d("scene A"), d("scene B"), d("scene C")])
        images = SlowImages()
        s = StorySession(FakeTranscriber(), director, images)
        s.add_text("a")
        await asyncio.sleep(0.02)     # director done with A, image A in flight
        s.add_text("b")
        await asyncio.sleep(0.015)    # B decided, waiting behind A
        s.add_text("c")               # C replaces B
        await s.idle()
        return s, images

    s, images = run(go())
    scenes = [p.scene for p in s.pictures]
    assert scenes[0] == "scene A"
    assert scenes[-1] == "scene C"
    assert "scene B" not in scenes


def test_non_story_and_no_new_moment_draw_nothing():
    async def go():
        director = ScriptedDirector([d("x", story=False, new=False), d("y", new=False)])
        s = StorySession(FakeTranscriber(), director, SlowImages())
        s.add_text("okay lie down sweetie")
        await s.idle()
        s.add_text("and the bunny was still there")
        await s.idle()
        return s

    s = run(go())
    assert s.pictures == []
    assert s.state.characters == [{"name": "Pip", "look": "white bunny"}]


def test_unsafe_scene_never_reaches_image_model():
    async def go():
        director = ScriptedDirector([d("The pirate pulls out a gun", caption="Bang, a gun!")])
        images = SlowImages()
        s = StorySession(FakeTranscriber(), director, images)
        s.add_text("the pirate pulled out a gun")
        await s.idle()
        return s, images

    s, images = run(go())
    assert len(images.prompts) == 1
    assert "gun" not in images.prompts[0].split("Scene:", 1)[1].split("\n")[0]
    assert "gun" not in s.pictures[0].caption


def test_director_failure_is_reported_and_pipeline_continues():
    class Flaky:
        n = 0

        async def decide(self, state, speech):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("boom")
            return d("ok scene")

    async def go():
        s = StorySession(FakeTranscriber(), Flaky(), SlowImages())
        drain = collect(s)
        s.add_text("one")
        await s.idle()
        s.add_text("two")
        await s.idle()
        return s, drain()

    s, events = run(go())
    assert any(e["type"] == "error" for e in events)
    assert len(s.pictures) == 1
