from fastapi.testclient import TestClient

from server.app import create_app


def test_full_http_flow():
    app = create_app()
    with TestClient(app) as c:
        assert c.get("/api/health").json()["fake_mode"] is True
        sid = c.post("/api/sessions").json()["id"]

        r = c.post(f"/api/sessions/{sid}/audio", files={"audio": ("chunk.mp4", b"\0" * 4000, "audio/mp4")})
        assert r.status_code == 202 and r.json()["accepted"]
        assert c.post(f"/api/sessions/{sid}/audio", files={"audio": ("c.mp4", b"\0" * 10, "audio/mp4")}).json() == {
            "accepted": False
        }
        r = c.post(f"/api/sessions/{sid}/text", json={"text": "A little owl flew over the sleepy town."})
        assert r.status_code == 202

        s = app.state.store.get(sid)
        c.portal.call(s.idle)
        assert len(s.pictures) >= 1

        pic = c.get(f"/api/sessions/{sid}/pictures/1")
        assert pic.status_code == 200 and pic.headers["content-type"].startswith("image/")
        assert c.get(f"/api/sessions/{sid}/pictures/99").status_code == 404
        assert c.get("/api/sessions/nope/pictures/1").status_code == 404

        assert "Story Pictures" in c.get("/").text
        assert c.get("/app.js").status_code == 200


def test_access_code_gate(monkeypatch):
    import dataclasses

    import server.app as app_module

    monkeypatch.setattr(app_module, "settings", dataclasses.replace(app_module.settings, access_code="moon42"))
    app = create_app()
    with TestClient(app, base_url="https://testserver") as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/").status_code == 200
        assert c.post("/api/sessions").status_code == 401
        assert c.post("/api/login", json={"code": "nope"}).status_code == 401
        assert c.post("/api/login", json={"code": " moon42 "}).status_code == 200
        assert c.post("/api/sessions").status_code == 200
