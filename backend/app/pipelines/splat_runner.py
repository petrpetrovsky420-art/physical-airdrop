"""Run the Gaussian-splat trainer (splat/train_splat.py) in its own Python environment.

gsplat ships prebuilt CUDA wheels only for some Python/torch combinations, so the trainer lives in a
separate venv (backend/.venv-splat, Python 3.10 + torch 2.4 cu124 + gsplat + pycolmap). If that venv
is missing or training fails, video mode falls back to the fused point cloud.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from .base import ProgressFn
from .geometry import Intrinsics

log = logging.getLogger(__name__)
BACKEND = Path(__file__).resolve().parents[2]
SCRIPT = BACKEND / "splat" / "train_splat.py"


def splat_python() -> Path | None:
    if not settings.splat_enabled:
        return None
    env = os.environ.get("AIRDROP_SPLAT_PYTHON")
    cands = [Path(env)] if env else []
    cands += [BACKEND / ".venv-splat" / "Scripts" / "python.exe", BACKEND / ".venv-splat" / "bin" / "python"]
    return next((c for c in cands if c.exists()), None)


def train_splats(work: Path, frames: list[np.ndarray], depths: list[np.ndarray], poses: list[np.ndarray | None],
                 K: Intrinsics, progress: ProgressFn, lo: float, hi: float,
                 meta_extra: dict | None = None) -> dict | None:
    """Returns the trainer's result.json (plus paths) or None when splats are unavailable/failed."""
    py = splat_python()
    if py is None:
        return None
    (work / "frames").mkdir(parents=True, exist_ok=True)
    for i, (f, d) in enumerate(zip(frames, depths)):
        cv2.imwrite(str(work / "frames" / f"{i:02d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        np.save(work / f"depth_{i:02d}.npy", d.astype(np.float32))
    np.save(work / "pnp_poses.npy", np.stack([p if p is not None else np.full((4, 4), np.nan) for p in poses]))
    h, w = frames[0].shape[:2]
    (work / "meta.json").write_text(json.dumps({
        "fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy, "width": w, "height": h,
        "iterations": settings.splat_iterations, "max_side": settings.splat_max_side,
        "max_points": settings.max_points, "max_gaussians": settings.splat_max_gaussians, **(meta_extra or {})}))
    cmd = [str(py), str(SCRIPT), str(work)]
    log.info("splat trainer: %s", " ".join(cmd))
    tail: list[str] = []
    try:
        # UTF-8 both ways: on Windows the default console code page garbles "·" in progress messages.
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(BACKEND),
                                encoding="utf-8", errors="replace", env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("PROGRESS "):
                _, pct, *msg = line.split(" ", 2)
                progress(lo + (hi - lo) * float(pct) / 100.0, msg[0] if msg else "")
            else:
                log.info("[splat] %s", line)
                tail = (tail + [line])[-15:]
        code = proc.wait(timeout=settings.splat_timeout_s)
    except Exception as exc:  # noqa: BLE001
        log.warning("splat trainer failed to run: %s", exc)
        return None
    if code != 0 or not (work / "scene.splat").exists():
        log.warning("splat trainer exited with %s:\n%s", code, "\n".join(tail))
        return {"error": tail[-1] if tail else f"exit code {code}"}
    res = json.loads((work / "result.json").read_text())
    res["splat_path"] = str(work / "scene.splat")
    res["points_path"] = str(work / "points.npz")
    return res
