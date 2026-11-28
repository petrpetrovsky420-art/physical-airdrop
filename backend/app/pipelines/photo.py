"""Pipeline A: single photo -> metric depth -> coloured point cloud (.ply)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import settings
from ..ply import write_ply
from .base import ProgressFn, ReconstructionResult
from .depth import get_depth_estimator
from .fill import layered_fill
from .geometry import (Intrinsics, align_to_floor, cv_to_three, depth_edge_mask, hfov_from_35mm_focal,
                       unproject)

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


def rgbd_to_points(rgb: np.ndarray, depth: np.ndarray, K: Intrinsics) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unproject RGB-D into a cv-frame cloud, dropping flying pixels and far/invalid depth.

    Returns (points, colours, per-point size in metres, valid mask). Each point is sized to cover
    its pixel footprint at its own depth, so near and far surfaces both render without gaps.
    """
    valid = depth_edge_mask(depth, settings.edge_threshold)
    valid &= (depth > 0.1) & (depth < settings.max_depth_m) & np.isfinite(depth)
    P = unproject(depth, K)
    base = 1.5 * depth / K.fx
    sizes = np.maximum(base, 1.15 * surface_footprint(P, valid))
    sizes = np.minimum(sizes, 6.0 * base)[valid].astype(np.float32)
    return P[valid], rgb[valid], sizes, valid


def surface_footprint(P: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-pixel spacing to the nearest valid neighbour along x and along y (the larger of the two).

    Surfaces seen at a grazing angle (floors, side walls) have rows far apart in 3D; sizing splats by
    this spacing instead of the pixel footprint closes the stripes between rows.
    """
    big = np.float32(1e6)

    def spacing(axis: int) -> np.ndarray:
        d = np.linalg.norm(np.diff(P, axis=axis), axis=-1).astype(np.float32)
        ok = np.logical_and(np.take(valid, range(0, P.shape[axis] - 1), axis=axis),
                            np.take(valid, range(1, P.shape[axis]), axis=axis))
        d = np.where(ok, d, big)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 0)
        prev = np.pad(d, pad, constant_values=big)
        pad[axis] = (0, 1)
        nxt = np.pad(d, pad, constant_values=big)
        return np.minimum(prev, nxt)

    f = np.maximum(spacing(0), spacing(1))
    return np.where(f >= big, 0.0, f).astype(np.float32)


def run_photo(image_path: Path, out_path: Path, progress: ProgressFn) -> ReconstructionResult:
    progress(3, "Loading image")
    rgb, hfov = load_image(image_path, settings.photo_max_side)
    h, w = rgb.shape[:2]
    K = Intrinsics.from_hfov(w, h, hfov)

    progress(8, "Loading depth model (first run downloads weights)")
    estimator, warning = get_depth_estimator()
    progress(25, f"Estimating depth: {estimator.name}")
    depth = estimator.predict(rgb, K.fx)

    progress(65, "Unprojecting RGB-D and removing flying pixels")
    pts_cv, cols, sizes, valid = rgbd_to_points(rgb, depth, K)
    if len(pts_cv) < 100:
        raise RuntimeError(f"Too few valid depth pixels to build a scene (everything closer than 0.1 m or "
                           f"further than {settings.max_depth_m} m?)")
    n_visible = len(pts_cv)
    if settings.photo_fill:
        progress(75, "Filling hidden background and object volume")
        fp, fc, fs = layered_fill(rgb, depth, valid, K, max_depth=settings.max_depth_m)
        pts_cv, cols, sizes = np.concatenate([pts_cv, fp]), np.concatenate([cols, fc]), np.concatenate([sizes, fs])
    pts = cv_to_three(pts_cv)

    progress(85, "Levelling scene onto the floor")
    # Anchor at the original camera: dropping the scene puts you where the photo was taken.
    pts, floor_found, cam_pos, cam_fwd = align_to_floor(pts, anchor="camera", return_camera=True)
    n_total = len(pts)
    if n_total > settings.max_points:
        idx = np.random.default_rng(0).choice(n_total, settings.max_points, replace=False)
        pts, cols, sizes = pts[idx], cols[idx], sizes[idx] * float(np.sqrt(n_total / settings.max_points))

    progress(95, "Writing .ply")
    write_ply(out_path, pts, cols, comments=[f"Physical AirDrop photo reconstruction ({estimator.name})"], sizes=sizes)
    median_depth = float(np.median(depth))
    point_size = float(np.clip(1.5 * median_depth / K.fx, 0.003, 0.03))
    warnings = [warning] if warning else []
    if not floor_found:
        warnings.append("No floor plane detected; scene placed by its lowest points.")
    progress(100, "Done")
    return ReconstructionResult(
        out_path, len(pts), point_size, method=f"photo: {estimator.name}", warnings=warnings,
        extra={"hfov_deg": round(hfov, 1), "image_size": [w, h], "median_depth_m": round(median_depth, 2),
               "floor_plane_found": floor_found, "neural_depth": estimator.neural,
               "visible_points": n_visible, "filled_points": n_total - n_visible, "anchor": "camera",
               "camera_height": round(float(cam_pos[1]), 3),
               "camera_forward": [round(float(v), 4) for v in cam_fwd]},
    )
