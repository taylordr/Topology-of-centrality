"""HTTP API + static web app.

Run:  uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import settings
from .session import SessionStore, StorySession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

MAX_AUDIO_BYTES = 5 * 1024 * 1024
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class TextIn(BaseModel):
    text: str


class LoginIn(BaseModel):
    code: str


COOKIE = "story_access"


def _cookie_value(code: str) -> str:
    return hashlib.sha256(("story-pictures:" + code).encode()).hexdigest()


def _make_components():
    if settings.fake_mode:
        from .director import FakeDirector
        from .providers import FakeImageMaker, FakeTranscriber

        return FakeTranscriber, FakeDirector, FakeImageMaker
    from .director import Director
    from .providers import ImageMaker, Transcriber

    return Transcriber, Director, ImageMaker


def create_app() -> FastAPI:
    transcriber_cls, director_cls, image_cls = _make_components()
    # Clients are shared across sessions; per-session state lives in StorySession.
    transcriber, director, image_maker = transcriber_cls(), director_cls(), image_cls()
    store = SessionStore(lambda: StorySession(transcriber, director, image_maker))
    app = FastAPI(title="Story Pictures")
    app.state.store = store
    background: set[asyncio.Task] = set()

    @app.middleware("http")
    async def require_access_code(request: Request, call_next):
        path = request.url.path
        if settings.access_code and path.startswith("/api/") and path not in ("/api/health", "/api/login"):
            given = request.cookies.get(COOKIE, "")
            if not hmac.compare_digest(given, _cookie_value(settings.access_code)):
                return JSONResponse({"detail": "access code required"}, status_code=401)
        return await call_next(request)

    @app.post("/api/login")
    async def login(body: LoginIn):
        if not settings.access_code:
            return {"ok": True}
        if not hmac.compare_digest(body.code.strip(), settings.access_code):
            raise HTTPException(401, "wrong code")
        resp = JSONResponse({"ok": True})
        resp.set_cookie(
            COOKIE, _cookie_value(settings.access_code),
            max_age=180 * 86400, httponly=True, secure=True, samesite="strict",
        )
        return resp

    def session_or_404(session_id: str) -> StorySession:
        s = store.get(session_id)
        if not s:
            raise HTTPException(404, "session not found")
        return s

    @app.get("/api/health")
    async def health():
        return {"ok": True, "fake_mode": settings.fake_mode}

    @app.post("/api/sessions")
    async def create_session():
        return {"id": store.create().id}

    @app.post("/api/sessions/{session_id}/audio", status_code=202)
    async def upload_audio(session_id: str, audio: UploadFile = File(...)):
        s = session_or_404(session_id)
        data = await audio.read()
        if len(data) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "audio chunk too large")
        if len(data) < 1000:  # an empty/aborted recording
            return {"accepted": False}
        # Return right away so the phone can keep recording; results arrive as events.
        task = asyncio.create_task(
            s.add_audio(data, audio.filename or "chunk.m4a", audio.content_type or "audio/mp4")
        )
        background.add(task)
        task.add_done_callback(background.discard)
        return {"accepted": True}

    @app.post("/api/sessions/{session_id}/text", status_code=202)
    async def add_text(session_id: str, body: TextIn):
        """Typed story text: handy for testing without a microphone."""
        session_or_404(session_id).add_text(body.text[:2000])
        return {"accepted": True}

    @app.get("/api/sessions/{session_id}/events")
    async def events(session_id: str, request: Request):
        s = session_or_404(session_id)
        q = s.subscribe()

        async def stream():
            try:
                hello = {"type": "hello", "pictures": [p.public(s.id) for p in s.pictures]}
                yield f"data: {json.dumps(hello)}\n\n"
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15)
                        yield f"data: {json.dumps(event)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                s.unsubscribe(q)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/sessions/{session_id}/pictures/{number}")
    async def picture(session_id: str, number: int):
        s = session_or_404(session_id)
        if not 1 <= number <= len(s.pictures):
            raise HTTPException(404, "picture not found")
        p = s.pictures[number - 1]
        return Response(p.data, media_type=p.mime, headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
    return app


app = create_app()
