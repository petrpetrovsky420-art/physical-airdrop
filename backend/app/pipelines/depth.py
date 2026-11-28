"""Monocular depth estimation.

Primary: Depth-Anything-V2 (Small) through HuggingFace transformers, on CUDA / MPS / CPU.
Fallback: a heuristic ground-plane depth so the full UX can be exercised on machines
without torch or without access to the model weights. Results produced with the fallback
are flagged (``DepthResult.neural == False``) and surfaced to the phone.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from ..config import settings
from ..device import detect_device

log = logging.getLogger(__name__)


class DepthEstimator(Protocol):
    name: str
    neural: bool

    def predict(self, rgb: np.ndarray, focal_px: float) -> np.ndarray:
        """RGB uint8 (H,W,3) -> metric depth (H,W) float32 in metres."""


@dataclass
class _Loaded:
    estimator: DepthEstimator
    warning: str | None


class NeuralDepth:
    neural = True

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        cfg = self.model.config
        self.metric = getattr(cfg, "depth_estimation_type", "relative") == "metric"
        self.max_depth = float(getattr(cfg, "max_depth", 20.0) or 20.0)
        self.name = f"{model_id} ({'metric' if self.metric else 'relative'}, {device})"
        self._lock = threading.Lock()

    def predict(self, rgb: np.ndarray, focal_px: float) -> np.ndarray:
        torch = self._torch
        h, w = rgb.shape[:2]
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with self._lock, torch.inference_mode():
            pred = self.model(**inputs).predicted_depth  # (1, h', w')
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode="bicubic",
                                                   align_corners=False)[0, 0]
        out = pred.detach().cpu().numpy().astype(np.float32)
        if self.metric:
            return np.clip(out, 0.05, self.max_depth)
        # Relative models predict affine-invariant disparity: map to depth with a median of ~2.5 m.
        disp = np.clip(out - np.percentile(out, 1), 1e-3, None)
        depth = 1.0 / disp
        depth *= 2.5 / float(np.median(depth))
        return np.clip(depth, 0.05, 50.0).astype(np.float32)


class HeuristicDepth:
    """Ground-plane prior: the camera is ~1.4 m above a floor, horizon slightly above centre.

    Rows below the horizon get the depth of the floor they would see; rows above are pushed
    to a back wall. A soft centre-weighted bump pulls the likely subject forward. This is NOT
    real reconstruction; it only exists so the pipeline is testable without model weights.
    """

    neural = False
    name = "heuristic ground-plane depth (no neural model available)"

    def predict(self, rgb: np.ndarray, focal_px: float) -> np.ndarray:
        h, w = rgb.shape[:2]
        cam_h, wall = 1.4, 5.0
        horizon = 0.42 * h
        v = np.arange(h, dtype=np.float32)[:, None]
        below = v - horizon
        floor_depth = np.where(below > 1.0, cam_h * focal_px / np.maximum(below, 1.0), wall)
        depth = np.minimum(floor_depth, wall).repeat(w, axis=1)
        # Centre-weighted "subject" bump, strength modulated by local texture so flat areas stay flat.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bump = np.exp(-(((xx - w / 2) / (0.28 * w)) ** 2 + ((yy - 0.55 * h) / (0.3 * h)) ** 2))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        texture = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), 6)
        texture = texture / (texture.max() + 1e-6)
        depth = depth * (1.0 - 0.45 * bump * (0.5 + 0.5 * texture))
        return cv2.GaussianBlur(depth, (0, 0), 2).astype(np.float32)


_lock = threading.Lock()
_loaded: _Loaded | None = None


def get_depth_estimator() -> tuple[DepthEstimator, str | None]:
    """Load (once) the best available estimator. Returns (estimator, warning-or-None)."""
    global _loaded
    with _lock:
        if _loaded is not None:
            return _loaded.estimator, _loaded.warning
        info = detect_device()
        warning: str | None = None
        estimator: DepthEstimator
        if info.torch_available and info.transformers_available:
            try:
                log.info("Loading depth model %s on %s ...", settings.depth_model, info.device)
                estimator = NeuralDepth(settings.depth_model, info.device)
                log.info("Depth model ready: %s", estimator.name)
            except Exception as exc:  # noqa: BLE001 - surface any load failure (offline, bad id, OOM)
                if not settings.allow_depth_fallback:
                    raise
                warning = f"Depth model '{settings.depth_model}' failed to load ({exc.__class__.__name__}: {exc}). Using heuristic depth."
                log.warning(warning)
                estimator = HeuristicDepth()
        else:
            if not settings.allow_depth_fallback:
                raise RuntimeError("torch/transformers not installed and AIRDROP_ALLOW_DEPTH_FALLBACK=0")
            warning = "torch/transformers not installed (pip install -r requirements-ml.txt). Using heuristic depth."
            log.warning(warning)
            estimator = HeuristicDepth()
        _loaded = _Loaded(estimator, warning)
        return estimator, warning


def reset_depth_estimator() -> None:
    """For tests."""
    global _loaded
    with _lock:
        _loaded = None
