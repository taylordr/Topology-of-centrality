"""Starts the real server (FAKE_MODE) and checks the Server-Sent Events stream."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_events_stream_delivers_transcript_and_picture():
    port = free_port()
    env = {**os.environ, "FAKE_MODE": "1", "MIN_SECONDS_BETWEEN_IMAGES": "0"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                httpx.get(base + "/api/health", timeout=0.5)
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        sid = httpx.post(base + "/api/sessions").json()["id"]
        seen = []
        with httpx.stream("GET", f"{base}/api/sessions/{sid}/events", timeout=10) as r:
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                ev = json.loads(line[5:])
                seen.append(ev["type"])
                if ev["type"] == "hello":
                    httpx.post(f"{base}/api/sessions/{sid}/text", json={"text": "A sleepy owl sat on the moon."})
                if ev["type"] == "picture":
                    assert httpx.get(base + ev["url"]).status_code == 200
                    break
        assert seen[0] == "hello" and "transcript" in seen and seen[-1] == "picture"
    finally:
        proc.terminate()
        proc.wait(5)
