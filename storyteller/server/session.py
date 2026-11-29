"""One storytelling session: audio in, transcript + pictures out.

Pipeline per session:

    audio chunk ──► transcribe ──► pending speech ──► director (Claude) ──► picture queue ──► image model
                       (serial)                       (one call at a time,      (latest scene wins,
                                                       batches new speech)       rate-limited)

Every stage publishes events to the session's subscribers (the phone, over
Server-Sent Events) so the screen updates as soon as anything is ready.
Nothing is written to disk: audio is discarded after transcription and
pictures live in memory until the session expires.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

from . import safety
from .config import settings
from .director import StoryState

log = logging.getLogger(__name__)


@dataclass
class Picture:
    number: int
    caption: str
    scene: str
    data: bytes
    mime: str

    def public(self, session_id: str) -> dict:
        return {
            "number": self.number,
            "caption": self.caption,
            "url": f"/api/sessions/{session_id}/pictures/{self.number}",
        }


@dataclass
class StorySession:
    transcriber: object
    director: object
    image_maker: object
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    transcript: list[str] = field(default_factory=list)
    pictures: list[Picture] = field(default_factory=list)
    state: StoryState = field(default_factory=StoryState)
    last_active: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self._subscribers: set[asyncio.Queue] = set()
        self._transcribe_lock = asyncio.Lock()
        self._pending_speech: list[str] = []
        self._director_task: asyncio.Task | None = None
        self._next_scene: tuple[str, str] | None = None  # (scene, caption), latest wins
        self._image_task: asyncio.Task | None = None
        self._last_image_started = 0.0

    # ------------------------------------------------------------------ events

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def publish(self, event: dict) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # a stalled client just misses updates

    def _status(self) -> None:
        # A task calling this from its own `finally` is finishing, so it doesn't count.
        me = asyncio.current_task()

        def busy(t: asyncio.Task | None) -> bool:
            return t is not None and t is not me and not t.done()

        if busy(self._image_task):
            state = "drawing"
        elif busy(self._director_task):
            state = "thinking"
        else:
            state = "listening"
        self.publish({"type": "status", "state": state})

    # ------------------------------------------------------------------ input

    async def add_audio(self, audio: bytes, filename: str, content_type: str) -> str:
        self.last_active = time.monotonic()
        # Serialize so transcripts land in the order the chunks were spoken.
        async with self._transcribe_lock:
            try:
                text = await self.transcriber.transcribe(audio, filename, content_type)
            except Exception:
                log.exception("transcription failed")
                self.publish({"type": "error", "message": "Couldn't hear that bit. Still listening."})
                return ""
        if text:
            self.add_text(text)
        return text

    def add_text(self, text: str) -> None:
        """Feed transcribed (or typed) story text into the pipeline."""
        text = text.strip()
        if not text:
            return
        self.last_active = time.monotonic()
        self.transcript.append(text)
        self.publish({"type": "transcript", "text": text})
        self._pending_speech.append(text)
        if not self._director_task or self._director_task.done():
            self._director_task = asyncio.create_task(self._run_director())
        self._status()

    # ------------------------------------------------------------------ director

    async def _run_director(self) -> None:
        try:
            while self._pending_speech:
                speech = " ".join(self._pending_speech)
                self._pending_speech.clear()
                try:
                    decision = await self.director.decide(self.state, speech)
                except Exception:
                    log.exception("director failed")
                    self.publish({"type": "error", "message": "Lost the thread for a moment. Keep going!"})
                    continue
                if decision is None:
                    continue
                if decision.is_story:
                    self.state.story_so_far = decision.story_so_far
                    self.state.setting = decision.setting
                    self.state.characters = decision.characters
                if decision.is_story and decision.new_moment and decision.scene.strip():
                    self._queue_picture(decision.scene.strip(), decision.caption.strip())
        finally:
            self._status()

    # ------------------------------------------------------------------ pictures

    def _queue_picture(self, scene: str, caption: str) -> None:
        scene, replaced = safety.check_scene(scene, self.state.setting)
        if replaced:
            log.warning("scene replaced by safety backstop")
            caption = "What a lovely place."
        if safety.blocked_terms(caption):
            caption = ""
        self._next_scene = (scene, caption)
        if not self._image_task or self._image_task.done():
            self._image_task = asyncio.create_task(self._run_images())

    async def _run_images(self) -> None:
        try:
            while self._next_scene:
                wait = settings.min_seconds_between_images - (time.monotonic() - self._last_image_started)
                if wait > 0:
                    await asyncio.sleep(wait)  # a newer scene may replace this one meanwhile
                scene, caption = self._next_scene
                self._next_scene = None
                self._last_image_started = time.monotonic()
                self._status()
                try:
                    data, mime = await self.image_maker.make(safety.build_image_prompt(scene))
                except Exception:
                    log.exception("image generation failed")
                    self.publish({"type": "error", "message": "That picture didn't work. Trying the next one."})
                    continue
                pic = Picture(len(self.pictures) + 1, caption, scene, data, mime)
                self.pictures.append(pic)
                self.state.last_scene = scene
                self.state.pictures_drawn = len(self.pictures)
                self.publish({"type": "picture", **pic.public(self.id)})
        finally:
            self._status()

    async def idle(self) -> None:
        """Wait until all queued work is done (used by tests)."""
        while True:
            tasks = [t for t in (self._director_task, self._image_task) if t and not t.done()]
            if not tasks and not self._pending_speech and not self._next_scene:
                return
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.sleep(0)


class SessionStore:
    def __init__(self, factory, ttl_seconds: float = 3 * 3600) -> None:
        self._factory = factory
        self._ttl = ttl_seconds
        self._sessions: dict[str, StorySession] = {}

    def create(self) -> StorySession:
        self._expire()
        s = self._factory()
        self._sessions[s.id] = s
        return s

    def get(self, session_id: str) -> StorySession | None:
        return self._sessions.get(session_id)

    def _expire(self) -> None:
        now = time.monotonic()
        for sid, s in list(self._sessions.items()):
            if now - s.last_active > self._ttl and not s._subscribers:
                del self._sessions[sid]
