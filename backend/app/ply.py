"""Minimal binary PLY reader/writer for coloured point clouds."""
from __future__ import annotations

from pathlib import Path

import numpy as np

_VERTEX_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray, comments: list[str] | None = None,
              sizes: np.ndarray | None = None) -> None:
    """Write an (N,3) float point array and (N,3) uint8 colour array as binary little-endian PLY.

    Coordinates are expected in the frontend's convention: metres, +Y up, floor at y=0,
    scene centred on x=z=0 (three.js / WebXR right-handed frame).
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors).reshape(-1, 3)
    if colors.dtype != np.uint8:
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    if len(points) != len(colors):
        raise ValueError(f"points ({len(points)}) and colors ({len(colors)}) differ in length")

    dtype = _VERTEX_DTYPE if sizes is None else np.dtype(_VERTEX_DTYPE.descr + [("size", "<f4")])
    data = np.empty(len(points), dtype=dtype)
    if sizes is not None:
        data["size"] = np.asarray(sizes, np.float32).reshape(-1)
    data["x"], data["y"], data["z"] = points[:, 0], points[:, 1], points[:, 2]
    data["red"], data["green"], data["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]

    header = ["ply", "format binary_little_endian 1.0"]
    header += [f"comment {c}" for c in (comments or [])]
    header += [
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if sizes is not None:
        header.append("property float size")  # suggested splat diameter in metres
    header += ["end_header"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(data.tobytes())


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a PLY written by :func:`write_ply`. Returns (points float32 (N,3), colors uint8 (N,3))."""
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    if header[0] != "ply" or "binary_little_endian" not in header[1]:
        raise ValueError("not a binary little-endian PLY")
    count = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    dtype = np.dtype(_VERTEX_DTYPE.descr + [("size", "<f4")]) if "property float size" in header else _VERTEX_DTYPE
    data = np.frombuffer(raw[end:], dtype=dtype, count=count)
    pts = np.stack([data["x"], data["y"], data["z"]], axis=1)
    cols = np.stack([data["red"], data["green"], data["blue"]], axis=1)
    return pts, cols
