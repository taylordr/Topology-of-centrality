"""The "director": Claude reads what the parent just said and decides what to draw.

Each call is stateless on the API side. The story memory we need (a short
summary, the setting, and a character sheet so the same bunny looks the same
in every picture) is kept in `StoryState` and sent back in every request.
That keeps each request small and fast no matter how long the story runs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import anthropic

from .config import settings

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are the illustrator's assistant for a bedtime-story app. A parent is telling \
a story out loud to a young child (ages roughly 2-8) and an app is drawing \
pictures to go with it, live. You receive the newest few seconds of speech \
(an automatic transcript, so expect mistakes, missing punctuation and stray \
words) plus a memory of the story so far. You decide whether the story has \
reached a new moment worth a new picture, and if so you describe that picture.

Describing the picture:
- Describe ONE simple moment: the main character(s) doing one thing in one \
place. At most three characters and a few props. No crowds, no busy scenes.
- Describe only what can be seen. No sounds, thoughts, dialogue or text.
- Reuse the exact look from the character sheet for every returning character \
(species, colors, clothing) so they stay consistent from picture to picture. \
Invent a simple, friendly look for any new character and add it to the sheet.
- Stay faithful to what the parent actually said. Do not add plot.

Keeping it kid-friendly (this matters more than accuracy):
- Every picture must be gentle and comforting enough for a toddler at bedtime.
- Soften anything scary: a dragon becomes a friendly, smiling dragon; a storm \
becomes a rainy sky seen from a cozy window; a wolf chasing someone becomes a \
curious wolf peeking from behind a tree; being lost becomes looking around a \
pretty forest. Show the safe, hopeful side of the moment.
- Never depict violence, injury, weapons, blood, death, fire destroying \
things, menacing monsters, crying in distress, nudity, romance beyond a hug, \
alcohol, drugs, or anything else not suitable for small children. If the \
moment cannot be shown gently, describe a calm picture of the current setting \
instead.
- If the speech is not part of the story (talking to the child, "okay lie \
down", background TV, silence, nonsense), set is_story to false and \
new_moment to false.

When to draw (new_moment):
- true when a new character appears, the place changes, or something new and \
visual happens.
- false when the parent is still describing the same moment, pausing, or the \
new speech adds nothing visual. Prefer fewer, meaningful pictures over many \
near-identical ones.
- If no picture has been drawn yet and there is any story content at all, \
draw one.

Always return the updated memory (setting, characters, story_so_far) even \
when new_moment is false. Keep story_so_far to three short sentences. The \
caption is a short, warm sentence a child would enjoy hearing, under 12 words.
"""

DIRECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "is_story": {"type": "boolean"},
        "new_moment": {"type": "boolean"},
        "scene": {"type": "string"},
        "caption": {"type": "string"},
        "setting": {"type": "string"},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "look": {"type": "string"}},
                "required": ["name", "look"],
                "additionalProperties": False,
            },
        },
        "story_so_far": {"type": "string"},
    },
    "required": ["is_story", "new_moment", "scene", "caption", "setting", "characters", "story_so_far"],
    "additionalProperties": False,
}


@dataclass
class StoryState:
    story_so_far: str = ""
    setting: str = ""
    characters: list[dict] = field(default_factory=list)
    last_scene: str = ""
    pictures_drawn: int = 0


@dataclass
class Decision:
    is_story: bool
    new_moment: bool
    scene: str
    caption: str
    setting: str
    characters: list[dict]
    story_so_far: str


def _user_message(state: StoryState, new_speech: str) -> str:
    memory = {
        "story_so_far": state.story_so_far or "(nothing yet)",
        "setting": state.setting or "(unknown)",
        "character_sheet": state.characters,
        "last_picture": state.last_scene or "(no picture drawn yet)",
        "pictures_drawn": state.pictures_drawn,
    }
    return (
        "<memory>\n" + json.dumps(memory, ensure_ascii=False, indent=1) + "\n</memory>\n\n"
        "<new_speech>\n" + new_speech.strip() + "\n</new_speech>"
    )


class Director:
    def __init__(self) -> None:
        self._client = anthropic.AsyncAnthropic()

    async def decide(self, state: StoryState, new_speech: str) -> Decision | None:
        response = await self._client.beta.messages.create(
            model=settings.director_model,
            max_tokens=4000,
            # Low effort keeps the picture loop snappy; the task is simple.
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": DIRECTOR_SCHEMA},
            },
            # If a request is ever declined by a safety classifier, retry it on
            # Anthropic's recommended fallback model instead of failing.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": _user_message(state, new_speech)}],
        )
        if response.stop_reason == "refusal":
            # Nothing to draw for this chunk; the story keeps going.
            log.info("director declined chunk: %s", getattr(response, "stop_details", None))
            return None
        if response.stop_reason == "max_tokens":
            log.warning("director hit max_tokens")
            return None
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            log.warning("director returned invalid JSON: %r", text[:200])
            return None
        return Decision(**{k: data[k] for k in DIRECTOR_SCHEMA["required"]})


class FakeDirector:
    """Offline stand-in used in FAKE_MODE and tests: any chunk of 3+ words is a new moment."""

    async def decide(self, state: StoryState, new_speech: str) -> Decision | None:
        speech = new_speech.strip()
        if len(speech.split()) < 3:
            return Decision(False, False, "", "", state.setting, state.characters, state.story_so_far)
        first_sentence = speech.split(".")[0].strip()
        return Decision(
            is_story=True,
            new_moment=True,
            scene=first_sentence,
            caption=first_sentence[:60],
            setting=state.setting or "a storybook land",
            characters=state.characters,
            story_so_far=(state.story_so_far + " " + first_sentence).strip()[-400:],
        )
