"""Pipeline A: single photo -> metric depth -> coloured point cloud (.ply)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import settings
from ..ply import write_ply
from .base import ProgressFn, ReconstructionResult
from .depth import get_depth_estimator
from .geometry import (Intrinsics, align_to_floor, cv_to_three, depth_edge_mask, hfov_from_35mm_focal,
                       limit_points, unproject)

_EXIF_FOCAL_35MM = 0xA405  # FocalLengthIn35mmFilm
_EXIF_IFD = 0x8769


def load_image(path: Path, max_side: int) -> tuple[np.ndarray, float]:
    """Load an upright RGB image resized to ``max_side``; returns (rgb uint8, horizontal FOV degrees)."""
    img = Image.open(path)
    focal35 = None
    try:
        exif = img.getexif()
        focal35 = exif.get_ifd(_EXIF_IFD).get(_EXIF_FOCAL_35MM) or exif.get(_EXIF_FOCAL_35MM)
    except Exception:  # noqa: BLE001 - EXIF is best-effort
        focal35 = None
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    rgb = np.asarray(img, dtype=np.uint8)
    hh, ww = rgb.shape[:2]
    hfov = hfov_from_35mm_focal(float(focal35), ww, hh) if focal35 else settings.default_hfov_deg
    return rgb, float(np.clip(hfov, 30.0, 120.0))


def rgbd_to_points(rgb: np.ndarray, depth: np.ndarray, K: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Unproject RGB-D into a cv-frame cloud, dropping flying pixels and far/invalid depth."""
    valid = depth_edge_mask(depth, settings.edge_threshold)
    valid &= (depth > 0.1) & (depth < settings.max_depth_m) & np.isfinite(depth)
    pts = unproject(depth, K)[valid]
    return pts, rgb[valid]


def run_photo(image_path: Path, out_path: Path, progress: ProgressFn) -> ReconstructionResult:
    progress(3, "Loading image")
    rgb, hfov = load_image(image_path, settings.photo_max_side)
    h, w = rgb.shape[:2]
    K = Intrinsics.from_hfov(w, h, hfov)

    progress(8, "Loading depth model (first run downloads weights)")
    estimator, warning = get_depth_estimator()
    progress(25, f"Estimating depth: {estimator.name}")
    depth = estimator.predict(rgb, K.fx)

    progress(70, "Unprojecting RGB-D and removing flying pixels")
    pts_cv, cols = rgbd_to_points(rgb, depth, K)
    if len(pts_cv) < 100:
        raise RuntimeError("Too few valid depth pixels to build a scene")
    pts = cv_to_three(pts_cv)

    progress(85, "Levelling scene onto the floor")
    pts, floor_found = align_to_floor(pts)
    pts, cols = limit_points(pts, cols, settings.max_points)

    progress(95, "Writing .ply")
    write_ply(out_path, pts, cols, comments=[f"Physical AirDrop photo reconstruction ({estimator.name})"])
    median_depth = float(np.median(depth))
    point_size = float(np.clip(1.6 * median_depth / K.fx, 0.003, 0.03))
    warnings = [warning] if warning else []
    if not floor_found:
        warnings.append("No floor plane detected; scene placed by its lowest points.")
    progress(100, "Done")
    return ReconstructionResult(
        out_path, len(pts), point_size, method=f"photo: {estimator.name}", warnings=warnings,
        extra={"hfov_deg": round(hfov, 1), "image_size": [w, h], "median_depth_m": round(median_depth, 2),
               "floor_plane_found": floor_found, "neural_depth": estimator.neural},
    )
