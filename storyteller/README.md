# Story Pictures

A parent tells a bedtime story out loud. The phone listens, and gentle
picture-book illustrations appear on screen as the story goes along.

```
iPhone (Safari / home-screen app)            Server (Python, FastAPI)
─────────────────────────────────            ───────────────────────────────────────────
mic ─► ~4–9 s chunks, cut at pauses ──POST──► speech-to-text (OpenAI gpt-4o-mini-transcribe)
                                                   │
                                                   ▼
                                             "director" (Claude): is this story? new moment?
                                             → one simple, kid-safe scene + caption
                                             → remembers characters so they stay consistent
                                                   │
                                                   ▼
                                             safety backstop + fixed picture-book style
                                                   │
                                                   ▼
screen ◄──────── Server-Sent Events ──────── image model (OpenAI gpt-image-1-mini)
```

## Keeping pictures kid-friendly

Several layers, so no single one has to be perfect:

1. **Claude rewrites every moment for a toddler audience.** Scary bits are
   softened (a dragon becomes a friendly dragon, a storm is seen from a cozy
   window), anything inappropriate is dropped, and each picture is limited to
   one simple moment with at most three characters. Speech that isn't part of
   the story ("okay, lie down sweetie") is ignored. See `server/director.py`.
2. **Word-list backstop.** If a scene still contains an obviously unsuitable
   word (weapon, blood, …) it's replaced with a calm picture of the setting.
   See `server/safety.py`.
3. **Fixed style wrapper.** Every image prompt is wrapped in the same soft
   watercolor picture-book style plus an explicit "never include" list
   (no text, nothing scary, no weapons, …).
4. **Image provider moderation** stays on.

Pictures are also rate-limited (default one every 8 s at most), and if the
story moves on while a picture is being drawn, only the newest scene is drawn
next — so the screen keeps up with the story instead of lagging behind it.

Privacy: audio is sent for transcription and then discarded; nothing is
written to disk. Pictures live in server memory until the session expires
(3 hours idle).

## Run it

```bash
cd storyteller
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY and OPENAI_API_KEY
set -a; source .env; set +a
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

No keys yet? `FAKE_MODE=1 uvicorn server.app:app --port 8000` runs everything
with a canned story and placeholder pictures.

### Deploy from your phone (Render)

1. Sign in at render.com with GitHub and give it access to this repo.
2. **New + → Blueprint**, pick this repo and the branch that has `render.yaml`.
3. Fill in `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and an `ACCESS_CODE` you
   make up, then **Apply**. The first build takes a few minutes.
4. Open the `https://….onrender.com` URL in Safari, enter the access code
   once, and tap the microphone.

On the free plan the server sleeps when unused, so the first visit after a
break can take about a minute to load. Always set `ACCESS_CODE` on a public
URL, or anyone who finds the link can spend your API credits.

### Using it on an iPhone

Safari only allows the microphone on **https** pages. Easiest options:

- **Tunnel** (quickest for trying it out):
  `cloudflared tunnel --url http://localhost:8000` (or `ngrok http 8000`) and
  open the https URL it prints on the phone.
- **Deploy** the server anywhere that gives you https (Fly.io, Render,
  Railway, a VPS behind Caddy…).

Then in Safari: Share → **Add to Home Screen** to get a full-screen app icon.
The app keeps the screen awake while listening.

Tip: put the phone where the child can see it and you can talk normally —
the transcriber copes fine with a phone a meter or two away.

## Tuning

Environment variables (see `.env.example`):

| Variable | Default | Notes |
|---|---|---|
| `DIRECTOR_MODEL` | `claude-opus-5-5` | The model that decides what to draw |
| `TRANSCRIBE_MODEL` | `gpt-4o-mini-transcribe` | |
| `IMAGE_MODEL` | `gpt-image-1-mini` | Any OpenAI image model |
| `IMAGE_QUALITY` | `low` | `low` is fastest (a few seconds); `medium`/`high` are prettier but slower |
| `MIN_SECONDS_BETWEEN_IMAGES` | `8` | Lower = more pictures, more cost |
| `ACCESS_CODE` | (none) | If set, each device must enter it once (kept in a cookie for 180 days) |

Rough latency from a spoken sentence to its picture: chunk length (4–9 s) +
transcription (~1 s) + director (~1–3 s) + image (~3–10 s depending on model
and quality).

## Tests

```bash
cd storyteller && python -m pytest -q
```

Tests run fully offline (fake transcriber, director and image maker) and
cover the pipeline ordering, "latest scene wins", the safety backstop, the
HTTP API, and the live event stream.

## Layout

```
server/app.py        HTTP API + static files
server/session.py    per-story pipeline (transcribe → director → pictures)
server/director.py   Claude prompt, schema and story memory
server/safety.py     style wrapper and word-list backstop
server/providers.py  OpenAI speech-to-text and images (+ offline fakes)
web/                 the phone UI (plain HTML/CSS/JS, no build step)
tests/
```

## Ideas for next steps

- Native iOS wrapper (SwiftUI + WKWebView, or a full native client using the
  same API) for App Store distribution and background audio.
- "Story book" export: save the pictures and captions as a PDF to re-read later.
- Let a parent pick an art style (watercolor, crayon, paper cut-out).
