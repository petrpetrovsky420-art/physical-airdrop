"""Shared geometry helpers: unprojection, flying-pixel removal, floor alignment, downsampling.

Conventions
-----------
* "cv" frame: OpenCV camera frame (x right, y down, z forward), metres.
* "three" frame: three.js / WebXR frame (x right, y up, z towards the viewer), metres.
  Final PLYs are in the three frame with the floor at y=0 and the scene centred on x=z=0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(f, f, width / 2.0, height / 2.0)

    def scaled(self, sx: float, sy: float) -> "Intrinsics":
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)


def hfov_from_35mm_focal(focal_35mm: float, width: int, height: int) -> float:
    """Horizontal FOV from a 35 mm-equivalent focal length (36x24 mm frame, diagonal-matched)."""
    diag_35 = math.hypot(36.0, 24.0)
    diag_px = math.hypot(width, height)
    sensor_w = diag_35 * width / diag_px
    return math.degrees(2.0 * math.atan(sensor_w / (2.0 * focal_35mm)))


def unproject(depth: np.ndarray, K: Intrinsics) -> np.ndarray:
    """Depth map (H,W) in metres -> (H,W,3) points in the cv camera frame."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth.astype(np.float32)
    x = (u - K.cx) / K.fx * z
    y = (v - K.cy) / K.fy * z
    return np.stack([x, y, z], axis=-1)


def depth_edge_mask(depth: np.ndarray, rel_threshold: float) -> np.ndarray:
    """True where depth is locally smooth.

    Pixels whose 3x3 neighbourhood spans a relative depth range above ``rel_threshold``
    sit on a depth discontinuity. Unprojecting them produces the "flying pixel" smear
    between foreground and background, so we drop them (and dilate the mask by one pixel
    so the split between subject and background is clean).
    """
    d = depth.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    dmax = cv2.dilate(d, kernel)
    dmin = cv2.erode(d, kernel)
    rel = (dmax - dmin) / np.maximum(d, 1e-6)
    edges = (rel > rel_threshold).astype(np.uint8)
    edges = cv2.dilate(edges, kernel)
    return edges == 0


def cv_to_three(points: np.ndarray) -> np.ndarray:
    out = points.astype(np.float32).copy()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def fit_floor_plane(points: np.ndarray, rng: np.random.Generator, iters: int = 200, tol: float = 0.03,
                    max_tilt_deg: float = 35.0) -> tuple[np.ndarray, float] | None:
    """RANSAC a roughly-horizontal plane among the lowest points (three frame).

    Returns (unit normal pointing up, offset d) with n.p + d = 0, or None if no plausible floor.
    """
    if len(points) < 200:
        return None
    y_cut = np.percentile(points[:, 1], 30)
    cand = points[points[:, 1] <= y_cut]
    if len(cand) > 20000:
        cand = cand[rng.choice(len(cand), 20000, replace=False)]
    best_inliers, best = 0, None
    cos_max = math.cos(math.radians(max_tilt_deg))
    for _ in range(iters):
        p = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if n[1] < 0:
            n = -n
        if n[1] < cos_max:
            continue
        d = -float(np.dot(n, p[0]))
        inliers = int(np.sum(np.abs(cand @ n + d) < tol))
        if inliers > best_inliers:
            best_inliers, best = inliers, (n, d)
    if best is None or best_inliers < 0.15 * len(cand):
        return None
    return best


def align_to_floor(points: np.ndarray, seed: int = 0, anchor: str = "center", return_camera: bool = False):
    """Rotate/translate a three-frame cloud so the floor is y=0.

    anchor="center": the scene's footprint is centred on x=z=0 (objects you look at from outside).
    anchor="camera": the original camera position (the origin of the input frame) ends up at x=z=0,
    so dropping the scene puts the user exactly where the photo was taken: "stepping into the photo".

    If a floor plane is found it is levelled; otherwise the 2nd-percentile height is used as floor.
    Returns (aligned points, floor_plane_found), plus the aligned camera position and viewing direction
    (three frame) if return_camera.
    """
    rng = np.random.default_rng(seed)
    pts = points.astype(np.float64)
    cam = np.zeros(3)
    R_total = np.eye(3)
    plane = fit_floor_plane(pts, rng)
    found = plane is not None
    if found:
        n, _ = plane
        R = _rotation_between(n, np.array([0.0, 1.0, 0.0]))
        pts = pts @ R.T
        cam = R @ cam
        R_total = R
    floor_y = np.percentile(pts[:, 1], 2)
    pts[:, 1] -= floor_y
    cam[1] -= floor_y
    if anchor == "camera":
        centre = cam[[0, 2]]
    else:
        lo = np.percentile(pts[:, [0, 2]], 2, axis=0)
        hi = np.percentile(pts[:, [0, 2]], 98, axis=0)
        centre = (lo + hi) / 2.0
    pts[:, 0] -= centre[0]
    pts[:, 2] -= centre[1]
    cam[0] -= centre[0]
    cam[2] -= centre[1]
    if return_camera:
        return pts.astype(np.float32), found, cam.astype(np.float32), (R_total @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    return pts.astype(np.float32), found


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """Average points and colours per voxel."""
    if len(points) == 0 or voxel <= 0:
        return points, colors
    keys = np.floor(points / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n = len(counts)
    out_p = np.zeros((n, 3), np.float64)
    out_c = np.zeros((n, 3), np.float64)
    np.add.at(out_p, inverse, points)
    np.add.at(out_c, inverse, colors.astype(np.float64))
    out_p /= counts[:, None]
    out_c /= counts[:, None]
    return out_p.astype(np.float32), np.clip(out_c, 0, 255).astype(np.uint8)


def limit_points(points: np.ndarray, colors: np.ndarray, max_points: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if len(points) <= max_points:
        return points, colors
    idx = np.random.default_rng(seed).choice(len(points), max_points, replace=False)
    idx.sort()
    return points[idx], colors[idx]
