"""End-to-end backend tests: demo / photo / video jobs through the real HTTP + WebSocket API."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

_TMP = tempfile.mkdtemp(prefix="airdrop-test-")
os.environ["AIRDROP_DATA_DIR"] = _TMP
os.environ.setdefault("AIRDROP_DEVICE", "cpu")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.ply import read_ply  # noqa: E402
from app.pipelines.geometry import depth_edge_mask  # noqa: E402


def synthetic_scene_image(w: int = 640, h: int = 480, shift: int = 0) -> np.ndarray:
    """Textured floor + wall + a box, so ORB has features and depth has an edge."""
    rng = np.random.default_rng(1)
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2] = (180, 190, 200)
    img[h // 2:] = (90, 120, 70)
    noise = rng.integers(0, 60, (h, w + 200, 1), dtype=np.uint8)
    img = cv2.add(img, np.repeat(noise[:, shift:shift + w], 3, axis=2))
    cv2.rectangle(img, (240 - shift, 200), (420 - shift, 380), (40, 60, 200), -1)
    for i in range(0, w + 200, 40):
        cv2.line(img, (i - shift, h // 2), (i - shift - 120, h), (30, 30, 30), 2)
        cv2.circle(img, (i - shift, 100 + (i % 120)), 8, (250, 250, 250), -1)
    return img


def run_job(client: TestClient, mode: str, files=None) -> dict:
    r = client.post("/api/reconstruct", data={"mode": mode}, files=files)
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    last = None
    with client.websocket_connect(f"/ws/{job_id}") as ws:
        progresses = []
        while True:
            last = ws.receive_json()
            progresses.append(last["progress"])
            if last["status"] in ("done", "error"):
                break
    assert last["status"] == "done", last
    assert progresses == sorted(progresses), "progress must be monotonic"
    assert last["progress"] == 100 and last["url"].endswith(".ply")
    ply = client.get(last["url"])
    assert ply.status_code == 200 and ply.content.startswith(b"ply\n")
    path = Path(_TMP) / "outputs" / Path(last["url"]).name
    pts, cols = read_ply(path)
    assert len(pts) == last["result"]["num_points"] > 1000
    assert np.isfinite(pts).all()
    # Floor-anchored: lowest points around y=0, centred around the origin.
    assert -0.5 < np.percentile(pts[:, 1], 2) < 0.2
    assert abs(np.median(pts[:, 0])) < 2.0
    return last


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"]


def test_demo_mode_is_fast(client):
    snap = run_job(client, "demo")
    assert snap["result"]["seconds"] < 1.0
    assert "bench" in snap["result"]["method"]


def test_photo_mode(client):
    ok, buf = cv2.imencode(".jpg", synthetic_scene_image())
    assert ok
    snap = run_job(client, "photo", files={"file": ("test.jpg", buf.tobytes(), "image/jpeg")})
    assert snap["result"]["image_size"] == [640, 480]


def test_video_mode(client, tmp_path):
    path = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for i in range(90):  # 3 s pan
        vw.write(synthetic_scene_image(shift=i))
    vw.release()
    snap = run_job(client, "video", files={"file": ("clip.mp4", path.read_bytes(), "video/mp4")})
    assert 12 <= snap["result"]["keyframes"] <= 20
    assert snap["result"]["registered_views"] >= 2


def test_bad_requests(client):
    assert client.post("/api/reconstruct", data={"mode": "photo"}).status_code == 400
    assert client.post("/api/reconstruct", data={"mode": "nope"}).status_code == 422
    r = client.post("/api/reconstruct", data={"mode": "photo"}, files={"file": ("x.exe", b"1", "application/octet-stream")})
    assert r.status_code == 415
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_edge_mask_removes_discontinuity():
    d = np.full((50, 50), 1.0, np.float32)
    d[:, 25:] = 4.0
    m = depth_edge_mask(d, 0.06)
    assert not m[:, 23:27].any() and m[:, :20].all() and m[:, 30:].all()


def test_private_network_preflight(client):
    r = client.options("/api/health", headers={
        "Origin": "https://example.github.io", "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Private-Network": "true"})
    assert r.status_code == 200, r.text
    assert r.headers.get("access-control-allow-private-network") == "true"
    assert r.headers.get("access-control-allow-origin") in ("*", "https://example.github.io")


def test_scenes_lists_finished_jobs(client):
    import time
    r = client.post("/api/reconstruct", data={"mode": "demo"})
    job_id = r.json()["job_id"]
    for _ in range(100):
        s = client.get(f"/api/jobs/{job_id}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert s["status"] == "done"
    scenes = client.get("/api/scenes").json()
    assert scenes and scenes[0]["url"].endswith(f"{job_id}.ply")
    assert scenes[0]["result"]["num_points"] > 0


def test_ai_views_mode(client, monkeypatch):
    """Photo + AI views (OpenCV stands in for Stable Diffusion): new cameras paint hidden areas."""
    monkeypatch.setenv("AIRDROP_AI_FAKE", "1")
    monkeypatch.setenv("AIRDROP_AI_VIEWS", "3")
    ok, buf = cv2.imencode(".jpg", synthetic_scene_image())
    snap = run_job(client, "ai", files={"file": ("test.jpg", buf.tobytes(), "image/jpeg")})
    assert snap["result"]["ai_views"] == 3
    assert (Path(_TMP) / "outputs" / Path(snap["result"]["views_preview"]).name).exists()
