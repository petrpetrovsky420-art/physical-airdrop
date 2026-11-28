"""Layered-depth fill for single-photo scenes, so you can step into the photo and look around objects.

A monocular depth map is a 2.5D shell: everything hidden behind a foreground object is missing,
and objects have no back side. Walking into the dropped scene therefore shows holes. This module
adds two cheap, deterministic layers (no extra model, runs in well under a second):

1. Background layer: pixels in front of their surroundings are "foreground"; behind them, the
   background depth and colour are inpainted (OpenCV Telea) from the surrounding background and
   unprojected, so the floor/wall continues behind objects.
2. Object volume: foreground pixels are extruded backwards towards that background (a few layers,
   slightly darkened), so objects read as solid when seen from the side.

This is geometric guessing, not generative AI: hidden areas are smooth continuations, not new detail.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import Intrinsics


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def _unproject_pixels(u: np.ndarray, v: np.ndarray, z: np.ndarray, K: Intrinsics) -> np.ndarray:
    return np.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], axis=1).astype(np.float32)


def foreground_mask(d: np.ndarray, good: np.ndarray, fg_ratio: float, edge_rel: float = 0.05) -> np.ndarray:
    """Pixels belonging to smooth depth regions that sit clearly in front of their surroundings.

    The depth map is cut into connected smooth regions along depth discontinuities; a region is
    foreground when the band just outside it is, by median, more than ``fg_ratio`` farther away.
    (A receding floor is one smooth region, so it is never mistaken for an object.)
    """
    kernel = np.ones((3, 3), np.uint8)
    dd = np.where(good, d, 0).astype(np.float32)
    rel = (cv2.dilate(dd, kernel) - cv2.erode(np.where(good, d, 1e6).astype(np.float32), kernel)) / np.maximum(d, 1e-3)
    smooth = good & (rel < edge_rel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(smooth.astype(np.uint8), connectivity=4)
    h, w = d.shape
    fg = np.zeros((h, w), bool)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:300] + 1
    band = 9
    for lab in order:
        x, y, bw, bh, area = stats[lab]
        if area < 150 or area > 0.6 * h * w:
            continue
        x0, y0 = max(0, x - band), max(0, y - band)
        x1, y1 = min(w, x + bw + band), min(h, y + bh + band)
        comp = labels[y0:y1, x0:x1] == lab
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8)).astype(bool) & ~comp
        ring &= good[y0:y1, x0:x1]
        if ring.sum() < 20:
            continue
        inside = float(np.median(d[y0:y1, x0:x1][comp]))
        outside = float(np.median(d[y0:y1, x0:x1][ring]))
        if (outside - inside) / max(inside, 1e-3) > fg_ratio:
            fg[y0:y1, x0:x1] |= comp
    return fg


def layered_fill(rgb: np.ndarray, depth: np.ndarray, valid: np.ndarray, K: Intrinsics, *,
                 fg_ratio: float = 0.12, max_thickness: float = 0.6, layers: int = 3,
                 max_depth: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return extra (points_cv (N,3), colours uint8 (N,3), sizes_m (N,)) to add to the photo cloud."""
    h, w = depth.shape
    d = depth.astype(np.float32)
    good = np.isfinite(d) & (d > 0.1) & (d < max_depth)

    fg = foreground_mask(d, good, fg_ratio)
    if fg.sum() < 50:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8), np.empty(0, np.float32)
    k = _odd(max(9, int(0.04 * max(h, w))))

    hole = cv2.dilate(fg.astype(np.uint8), np.ones((7, 7), np.uint8))
    hole |= (~good).astype(np.uint8)

    # Inpaint at half resolution (fast), then upsample.
    s = 0.5
    sw, sh = max(8, int(w * s)), max(8, int(h * s))
    d_small = cv2.resize(np.where(good, d, 0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_NEAREST)
    m_small = cv2.resize(hole, (sw, sh), interpolation=cv2.INTER_NEAREST)
    c_small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    radius = max(5, k // 4)
    bg_d = cv2.resize(cv2.inpaint(d_small, m_small, radius, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_LINEAR)
    bg_c = cv2.resize(cv2.inpaint(c_small, m_small, radius, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_LINEAR)
    bg_c = cv2.GaussianBlur(bg_c, (0, 0), 1.5)

    pts, cols, sizes = [], [], []

    # 1) Background behind foreground objects (and where depth was invalid/removed as flying pixels).
    behind = hole.astype(bool) & np.isfinite(bg_d) & (bg_d > 0.1) & (bg_d < max_depth)
    behind &= ~good | (bg_d > d * (1 + fg_ratio * 0.5))
    behind &= ~(valid & ~fg)  # don't duplicate visible background
    v, u = np.nonzero(behind)
    if len(u):
        z = bg_d[v, u]
        pts.append(_unproject_pixels(u.astype(np.float32), v.astype(np.float32), z, K))
        cols.append((bg_c[v, u].astype(np.float32) * 0.92).astype(np.uint8))
        sizes.append(1.5 * z / K.fx)

    # 2) Back-extrude foreground objects towards the background (every 2nd pixel per layer).
    sub = np.zeros_like(fg)
    sub[::2, ::2] = True
    v, u = np.nonzero(fg & valid & sub)
    if len(u):
        z0 = d[v, u]
        gap = np.clip(bg_d[v, u] - z0, 0.0, None)
        thick = np.clip(0.6 * gap, 0.03, max_thickness)
        base = rgb[v, u].astype(np.float32)
        for i in range(1, layers + 1):
            z = z0 + thick * (i / layers)
            pts.append(_unproject_pixels(u.astype(np.float32), v.astype(np.float32), z, K))
            cols.append(np.clip(base * (1.0 - 0.18 * i / layers), 0, 255).astype(np.uint8))
            sizes.append(2.8 * z / K.fx)

    return np.concatenate(pts), np.concatenate(cols), np.concatenate(sizes).astype(np.float32)
