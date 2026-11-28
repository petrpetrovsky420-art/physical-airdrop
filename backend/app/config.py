"""Runtime configuration, all overridable through environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("AIRDROP_DATA_DIR", BACKEND_DIR / "data")))
    frontend_dist: Path = field(default_factory=lambda: Path(os.environ.get("AIRDROP_FRONTEND_DIST", REPO_DIR / "frontend" / "dist")))
    certs_dir: Path = field(default_factory=lambda: Path(os.environ.get("AIRDROP_CERTS_DIR", REPO_DIR / "certs")))

    # HuggingFace id of the monocular depth model. The metric indoor variant returns
    # depth in metres, which is what a 1:1 life-size drop needs.
    depth_model: str = os.environ.get("AIRDROP_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    # "auto" | "cuda" | "mps" | "cpu"
    device: str = os.environ.get("AIRDROP_DEVICE", "auto")
    # Allow photo/video jobs to fall back to heuristic depth when torch/weights are missing.
    allow_depth_fallback: bool = os.environ.get("AIRDROP_ALLOW_DEPTH_FALLBACK", "1") != "0"

    max_upload_mb: int = _env_int("AIRDROP_MAX_UPLOAD_MB", 300)
    # Upper bound on points written to a .ply (mobile GPUs struggle above ~300k).
    max_points: int = _env_int("AIRDROP_MAX_POINTS", 450_000)
    # Longest side the photo is resized to before depth inference / unprojection.
    photo_max_side: int = _env_int("AIRDROP_PHOTO_MAX_SIDE", 768)
    # Layered-depth fill (inpainted background behind objects + object volume) for photo scenes.
    photo_fill: bool = os.environ.get("AIRDROP_PHOTO_FILL", "1") != "0"
    # Assumed horizontal field of view when EXIF has no focal length (typical phone main camera).
    default_hfov_deg: float = _env_float("AIRDROP_DEFAULT_HFOV", 66.0)
    # Relative depth-gradient threshold for removing "flying pixels" at depth discontinuities.
    edge_threshold: float = _env_float("AIRDROP_EDGE_THRESHOLD", 0.06)
    # Points further than this (metres) are dropped; far background makes the scene enormous.
    max_depth_m: float = _env_float("AIRDROP_MAX_DEPTH", 8.0)

    video_min_keyframes: int = _env_int("AIRDROP_VIDEO_MIN_KEYFRAMES", 12)
    video_max_keyframes: int = _env_int("AIRDROP_VIDEO_MAX_KEYFRAMES", 20)
    # Gaussian splats for video (needs backend/.venv-splat, see README)
    splat_enabled: bool = os.environ.get("AIRDROP_SPLAT", "1") != "0"
    splat_iterations: int = _env_int("AIRDROP_SPLAT_ITERS", 6000)
    splat_max_side: int = _env_int("AIRDROP_SPLAT_MAX_SIDE", 640)
    splat_max_gaussians: int = _env_int("AIRDROP_SPLAT_MAX_GAUSSIANS", 220_000)
    splat_timeout_s: int = _env_int("AIRDROP_SPLAT_TIMEOUT", 1800)
    voxel_size_m: float = _env_float("AIRDROP_VOXEL_SIZE", 0.01)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"


settings = Settings()
