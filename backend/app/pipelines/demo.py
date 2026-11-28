"""Instant test scene: a procedural park bench on a patch of grass (no model weights needed)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..ply import write_ply
from .base import ProgressFn, ReconstructionResult


class _Builder:
    def __init__(self, seed: int = 7) -> None:
        self.rng = np.random.default_rng(seed)
        self.pts: list[np.ndarray] = []
        self.cols: list[np.ndarray] = []

    def _add(self, p: np.ndarray, base_rgb: tuple[int, int, int], var: float) -> None:
        c = np.array(base_rgb, np.float32)[None, :] * (1.0 + self.rng.normal(0, var, (len(p), 1)))
        c += self.rng.normal(0, 6, c.shape)
        self.pts.append(p.astype(np.float32))
        self.cols.append(np.clip(c, 0, 255).astype(np.uint8))

    def box(self, center, size, density: float, rgb, var: float = 0.08) -> None:
        """Points sampled uniformly over the 6 faces of an axis-aligned box."""
        sx, sy, sz = size
        areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy])
        n = max(int(areas.sum() * density), 12)
        face = self.rng.choice(6, n, p=areas / areas.sum())
        uvw = self.rng.uniform(-0.5, 0.5, (n, 3))
        axis = face // 2
        sign = np.where(face % 2 == 0, -0.5, 0.5)
        uvw[np.arange(n), axis] = sign
        p = uvw * np.array(size)[None, :] + np.array(center)[None, :]
        self._add(p, rgb, var)

    def cylinder(self, base, radius: float, height: float, density: float, rgb, var: float = 0.08) -> None:
        n = max(int(2 * math.pi * radius * height * density), 12)
        a = self.rng.uniform(0, 2 * math.pi, n)
        h = self.rng.uniform(0, height, n)
        p = np.stack([base[0] + radius * np.cos(a), base[1] + h, base[2] + radius * np.sin(a)], 1)
        self._add(p, rgb, var)

    def blob(self, center, radius: float, n: int, rgb, var: float = 0.15) -> None:
        d = self.rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        r = radius * (0.75 + 0.25 * self.rng.random((n, 1))) * (1 + 0.15 * np.sin(5 * d[:, :1]) * np.cos(4 * d[:, 2:]))
        self._add(np.array(center)[None, :] + d * r, rgb, var)

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate(self.pts), np.concatenate(self.cols)


def build_bench_scene(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Return (points (N,3) in metres, three frame, floor y=0; colours uint8)."""
    b = _Builder(seed)
    rng = b.rng
    D = 9000  # points per square metre on surfaces

    # Grass disc (r=2.2 m) with gravel path in front of the bench.
    n = 70000
    r = 2.2 * np.sqrt(rng.random(n))
    a = rng.uniform(0, 2 * math.pi, n)
    gp = np.stack([r * np.cos(a), rng.normal(0, 0.006, n).clip(0, None), r * np.sin(a)], 1)
    path = np.abs(gp[:, 2] - 0.55) < 0.35
    grass = np.array([62, 128, 48], np.float32) * (0.75 + 0.5 * rng.random((n, 1)))
    gravel = np.array([170, 160, 140], np.float32) * (0.8 + 0.3 * rng.random((n, 1)))
    col = np.where(path[:, None], gravel, grass)
    b.pts.append(gp.astype(np.float32))
    b.cols.append(np.clip(col, 0, 255).astype(np.uint8))
    # Grass tufts
    tufts = ~path & (rng.random(n) < 0.12)
    tp = gp[tufts].copy()
    tp[:, 1] += rng.uniform(0.01, 0.07, len(tp))
    b._add(tp, (80, 150, 55), 0.2)
    # Flowers
    for _ in range(40):
        ang, rad = rng.uniform(0, 2 * math.pi), rng.uniform(1.0, 2.1)
        cx, cz = rad * math.cos(ang), rad * math.sin(ang)
        if abs(cz - 0.55) < 0.4:
            continue
        b.blob((cx, 0.08, cz), 0.025, 60, tuple(int(v) for v in rng.choice([(230, 60, 80), (250, 220, 60), (240, 240, 250), (160, 90, 220)])), 0.05)

    # Bench (1.6 m wide), seat at 0.45 m, centred at origin, facing +z (towards the viewer).
    wood, iron = (150, 95, 50), (35, 38, 40)
    width = 1.6
    for i in range(5):  # seat slats
        z = -0.2 + i * 0.1
        b.box((0, 0.45, z), (width, 0.035, 0.075), D, wood)
    for i in range(4):  # backrest slats, tilted back slightly
        y = 0.58 + i * 0.11
        z = -0.25 - (y - 0.55) * 0.18
        b.box((0, y, z), (width, 0.08, 0.03), D, wood)
    for x in (-0.68, 0.68):  # cast-iron side frames
        b.box((x, 0.22, 0.12), (0.05, 0.44, 0.05), D, iron, 0.04)    # front leg
        b.box((x, 0.45, -0.28), (0.05, 0.9, 0.05), D, iron, 0.04)    # back leg / back support
        b.box((x, 0.43, -0.05), (0.05, 0.04, 0.48), D, iron, 0.04)   # seat rail
        b.box((x, 0.66, -0.06), (0.06, 0.035, 0.46), D, iron, 0.04)  # armrest
        b.box((x, 0.55, 0.15), (0.04, 0.22, 0.04), D, iron, 0.04)    # armrest post
        b.box((x, 0.06, -0.08), (0.05, 0.04, 0.42), D, iron, 0.04)   # foot bar

    # Lamp post to the right, small tree behind-left.
    b.cylinder((1.35, 0, -0.5), 0.045, 2.4, D, (30, 32, 35), 0.04)
    b.blob((1.35, 2.48, -0.5), 0.13, 2500, (255, 230, 160), 0.03)
    b.cylinder((-1.4, 0, -1.0), 0.09, 1.5, D, (95, 70, 45), 0.1)
    for dx, dy, dz, rad in [(0, 2.0, 0, 0.6), (0.35, 1.8, 0.2, 0.42), (-0.35, 1.85, -0.15, 0.45), (0.05, 2.35, -0.1, 0.4)]:
        b.blob((-1.4 + dx, dy, -1.0 + dz), rad, 9000, (55, 120, 45), 0.25)

    return b.build()


def run_demo(out_path: Path, progress: ProgressFn) -> ReconstructionResult:
    progress(10, "Generating procedural park bench")
    pts, cols = build_bench_scene()
    progress(70, "Writing point cloud")
    write_ply(out_path, pts, cols, comments=["Physical AirDrop demo scene: park bench"])
    progress(100, "Done")
    return ReconstructionResult(out_path, len(pts), point_size=0.012, method="demo: procedural park bench")
