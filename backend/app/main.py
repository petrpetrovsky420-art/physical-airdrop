"""FastAPI app: upload -> background reconstruction -> WebSocket progress -> .ply download.

Also serves the built frontend (frontend/dist) so a single HTTPS origin (port 8443) is all
the phone needs: one `adb reverse tcp:8443 tcp:8443` on Android, or the PC's LAN IP over Wi-Fi.
"""
from __future__ import annotations

import asyncio
import json
import inspect
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .device import detect_device
from .jobs import JobManager
from .pipelines.ai_views import run_ai_photo
from .pipelines.demo import run_demo
from .pipelines.photo import run_photo
from .pipelines.video import run_video

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("airdrop")

Mode = Literal["photo", "video", "demo", "ai"]
jobs = JobManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    jobs.bind_loop(asyncio.get_running_loop())
    info = detect_device()
    log.info("Compute device: %s (%s); torch=%s transformers=%s", info.device, info.name, info.torch_version,
             info.transformers_available)
    if not settings.frontend_dist.exists():
        log.warning("Frontend not built (%s missing): run `npm run build` in /frontend", settings.frontend_dist)
    yield


app = FastAPI(title="Physical AirDrop backend", version="0.1.0", lifespan=lifespan)
# allow_private_network: let the installed web app (served from the internet, e.g. GitHub Pages)
# reach this PC on the LAN. Chrome's Private Network Access preflight carries
# `Access-Control-Request-Private-Network: true`; without the opt-in Starlette rejects it with 400.
_cors = dict(allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
    _cors["allow_private_network"] = True
app.add_middleware(CORSMiddleware, **_cors)


@app.middleware("http")
async def private_network_access(request: Request, call_next):
    """Fallback for older Starlette without allow_private_network: add the opt-in header ourselves."""
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network") == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "device": detect_device().as_dict(), "depth_model": settings.depth_model,
            "frontend_built": settings.frontend_dist.exists()}


_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}
_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".3gp"}


@app.post("/api/reconstruct")
async def reconstruct(mode: Mode = Form("photo"), file: UploadFile | None = File(None)) -> dict:
    """multipart/form-data: ``mode`` = photo | video | demo | ai (photo + AI-invented views), ``file`` = image or video (not needed for demo)."""
    job = jobs.create(mode)
    out_path = settings.outputs_dir / f"{job.id}.ply"

    if mode == "demo":
        asyncio.create_task(jobs.run(job, lambda p: run_demo(out_path, p)))
        return {"job_id": job.id}

    if file is None or not file.filename:
        raise HTTPException(400, f"mode={mode} requires a file")
    ext = Path(file.filename).suffix.lower() or (".mp4" if mode == "video" else ".jpg")
    allowed = _VIDEO_EXT if mode == "video" else _IMAGE_EXT
    if ext not in allowed:
        raise HTTPException(415, f"Unsupported {mode} file type '{ext}'")
    upload_path = settings.uploads_dir / f"{job.id}{ext}"
    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    with open(upload_path, "wb") as f:
        while chunk := await file.read(1 << 20):
            written += len(chunk)
            if written > limit:
                f.close()
                upload_path.unlink(missing_ok=True)
                raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
            f.write(chunk)

    if ext in {".heic", ".heif"}:
        _ensure_heif_support()
    runner = {"photo": run_photo, "video": run_video, "ai": run_ai_photo}[mode]
    asyncio.create_task(jobs.run(job, lambda p: runner(upload_path, out_path, p)))
    return {"job_id": job.id}


def _ensure_heif_support() -> None:
    try:
        from pillow_heif import register_heif_opener  # type: ignore[import-not-found]
        register_heif_opener()
    except ImportError:
        log.warning("HEIC upload received but pillow-heif is not installed (pip install pillow-heif)")


@app.get("/api/scenes")
def scenes(limit: int = 10) -> list[dict]:
    """Finished scenes on disk, newest first ({url, result}), so the phone can reopen one without re-recording."""
    out = []
    for ply in sorted(settings.outputs_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        meta = ply.with_suffix(".json")
        if meta.exists():
            try:
                out.append(json.loads(meta.read_text(encoding="utf-8")))
                continue
            except ValueError:
                pass
        # Older scene without metadata: enough to view it (no photo card).
        result = {"num_points": 0, "point_size": 0.01, "method": "saved scene", "warnings": [], "seconds": 0,
                  "anchor": "camera"}
        if ply.with_suffix(".splat").exists():
            result["splat_url"] = f"/outputs/{ply.stem}.splat"
        out.append({"url": f"/outputs/{ply.name}", "result": result})
    return out


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    """Polling fallback for clients where the WebSocket fails (e.g. a proxy or cert issue)."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return job.snapshot()


@app.websocket("/ws/{job_id}")
async def job_ws(ws: WebSocket, job_id: str) -> None:
    await ws.accept()
    job = jobs.get(job_id)
    if job is None:
        await ws.send_json({"job_id": job_id, "status": "error", "error": "Unknown job", "progress": 0})
        await ws.close()
        return
    q = jobs.subscribe(job)
    try:
        while True:
            snap = await q.get()
            await ws.send_json(snap)
            if snap["status"] in ("done", "error"):
                break
        await ws.close()
    except WebSocketDisconnect:
        pass
    finally:
        jobs.unsubscribe(job, q)


@app.get("/ca.crt")
def ca_cert() -> FileResponse:
    """Local CA certificate: install it on the phone once so https://<PC-IP>:8443 is trusted over Wi-Fi."""
    path = settings.certs_dir / "ca.crt"
    if not path.exists():
        raise HTTPException(404, "No local CA generated")
    return FileResponse(path, media_type="application/x-x509-ca-cert", filename="physical-airdrop-ca.crt")


settings.outputs_dir.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=settings.outputs_dir), name="outputs")


class _SPAStatic(StaticFiles):
    async def get_response(self, path, scope):  # type: ignore[override]
        try:
            return await super().get_response(path, scope)
        except Exception:  # noqa: BLE001 - unknown routes serve index.html
            return await super().get_response("index.html", scope)


if settings.frontend_dist.exists():
    app.mount("/", _SPAStatic(directory=settings.frontend_dist, html=True), name="frontend")
else:
    @app.get("/")
    def no_frontend() -> JSONResponse:
        return JSONResponse({"error": "Frontend not built. Run: cd frontend && npm install && npm run build"}, 503)

