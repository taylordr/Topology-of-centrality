"""Speech-to-text and image generation, with fake versions for offline use."""

from __future__ import annotations

import base64
import html
import itertools
import logging

from .config import settings

log = logging.getLogger(__name__)

# Gives the transcriber context so it spells common story words well and
# doesn't hallucinate text during quiet moments.
TRANSCRIBE_HINT = (
    "A parent telling a bedtime story to a young child. "
    "Once upon a time, there was a little bunny, a dragon, a princess, a forest."
)


class Transcriber:
    def __init__(self) -> None:
        import openai

        self._client = openai.AsyncOpenAI()

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> str:
        result = await self._client.audio.transcriptions.create(
            model=settings.transcribe_model,
            file=(filename, audio, content_type),
            prompt=TRANSCRIBE_HINT,
            response_format="text",
        )
        return (result if isinstance(result, str) else getattr(result, "text", "")).strip()


class ImageMaker:
    def __init__(self) -> None:
        import openai

        self._client = openai.AsyncOpenAI()

    async def make(self, prompt: str) -> tuple[bytes, str]:
        """Return (image bytes, mime type)."""
        result = await self._client.images.generate(
            model=settings.image_model,
            prompt=prompt,
            size=settings.image_size,
            quality=settings.image_quality,
            moderation="auto",  # keep the provider's own safety filter on
            output_format="jpeg",
            n=1,
        )
        return base64.b64decode(result.data[0].b64_json), "image/jpeg"


# --------------------------------------------------------------------------- fakes

FAKE_STORY = [
    "Once upon a time there was a little bunny named Pip who lived in a cozy burrow.",
    "One morning Pip hopped out into a meadow full of yellow flowers.",
    "okay sweetie lie down, good",
    "In the meadow Pip met a friendly turtle named Tilly who wore a red scarf.",
    "Together they found a shiny blue river and floated on a big green leaf.",
    "When the stars came out, Pip and Tilly snuggled up and fell fast asleep.",
]


class FakeTranscriber:
    def __init__(self) -> None:
        self._lines = itertools.cycle(FAKE_STORY)

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> str:
        return next(self._lines)


_PALETTE = ["#FFD6A5", "#CAFFBF", "#9BF6FF", "#BDB2FF", "#FFC6FF", "#FDFFB6"]


class FakeImageMaker:
    def __init__(self) -> None:
        self._n = 0

    async def make(self, prompt: str) -> tuple[bytes, str]:
        self._n += 1
        scene = prompt.split("Scene:", 1)[-1].split("\n", 1)[0].strip()
        bg = _PALETTE[self._n % len(_PALETTE)]
        words = html.escape(scene).split()
        lines = [" ".join(words[i : i + 5]) for i in range(0, min(len(words), 20), 5)]
        tspans = "".join(f'<tspan x="512" dy="{0 if i == 0 else 56}">{t}</tspan>' for i, t in enumerate(lines))
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
<rect width="1024" height="1024" fill="{bg}"/>
<circle cx="820" cy="200" r="90" fill="#FFF3B0"/>
<ellipse cx="512" cy="1000" rx="700" ry="260" fill="#B5E48C"/>
<text x="512" y="440" font-family="sans-serif" font-size="44" text-anchor="middle" fill="#3a3a5a">{tspans}</text>
<text x="512" y="900" font-family="sans-serif" font-size="30" text-anchor="middle" fill="#3a3a5a">placeholder picture #{self._n}</text>
</svg>"""
        return svg.encode(), "image/svg+xml"
