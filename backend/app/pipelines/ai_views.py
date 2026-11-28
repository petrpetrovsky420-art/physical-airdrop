"""Pipeline C: one photo -> AI-invented extra viewpoints -> Gaussian splats you can walk around.

Built for a 4 GB GPU (NVIDIA T600), so no multi-view diffusion model (those need 20+ GB). Instead a
"warp and inpaint" loop in the spirit of LucidDreamer / Text2Room:

1. Metric depth of the photo (Depth-Anything-V2) -> coloured point cloud in the photo's camera frame.
2. For each new camera on a short path around the scene (step back, orbit left/right, pan, up/down):
   render the current cloud into that camera, find the holes (surfaces hidden behind objects or
   outside the original frame), and let Stable Diffusion 1.5 inpainting paint them.
3. Depth of the painted view, scale-aligned to the rendered depth on the pixels we already knew, gives
   3D positions for the painted pixels; they join the cloud, so later views stay consistent with it.
4. All views (the real photo weighted highest) + their known camera poses train Gaussian splats with
   the same trainer as video mode (COLMAP is skipped: the poses are exact by construction).

Everything that was not visible in the photo is invented by the AI. The real photo stays the
reference: its pixels are never repainted.

Set AIRDROP_AI_FAKE=1 to replace Stable Diffusion with OpenCV inpainting (tests, machines without GPU).
"""
from __future__ import annotations

import gc
import logging
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from ..ply import write_ply
from .base import ProgressFn, ReconstructionResult
from .depth import get_depth_estimator
from .geometry import Intrinsics, align_to_floor, cv_to_three, depth_edge_mask, unproject
from .photo import load_image
from .splat_runner import splat_python, train_splats

log = logging.getLogger(__name__)

INPAINT_MODELS = [
    os.environ.get("AIRDROP_INPAINT_MODEL", ""),
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "Lykon/dreamshaper-8-inpainting",
]
DEFAULT_PROMPT = ("a realistic photo of the same room interior, continuing the walls, floor and furniture, "
                  "natural light, sharp, highly detailed")
NEGATIVE_PROMPT = ("person, people, human, child, girl, boy, face, hands, body, animal, text, watermark, frame, "
                   "border, blurry, lowres, cartoon, painting, drawing, distorted, duplicate")


# ---------------------------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------------------------
def _ry(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


@dataclass
class View:
    name: str
    c2w: np.ndarray  # 4x4, cv frame, world = the photo's camera frame


def camera_path(focus: float) -> list[View]:
    """New cameras, ordered so each one mostly extends what the previous ones already painted.

    ``focus`` is the distance (m) to the point the orbits turn around. Yaw > 0 turns the view to the
    right; pitch > 0 looks up. Positions are in the cv frame (x right, y down, z forward).
    """
    pivot = np.array([0.0, 0.0, focus])

    def orbit(yaw: float, back: float = 0.0, up: float = 0.0, pitch: float = 0.0) -> np.ndarray:
        R = _ry(yaw) @ _rx(pitch)
        fwd = R @ np.array([0.0, 0.0, 1.0])
        pos = pivot - fwd * (focus + back) + np.array([0.0, -up, 0.0])
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = pos
        return M

    def pan(yaw: float, back: float = 0.0, pitch: float = 0.0) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = _ry(yaw) @ _rx(pitch)
        M[:3, 3] = [0.0, 0.0, -back]
        return M

    b = min(0.6, 0.35 * focus)
    plan = [
        ("back", pan(0, back=b)),
        ("orbit_r10", orbit(10)), ("orbit_l10", orbit(-10)),
        ("orbit_r20", orbit(20)), ("orbit_l20", orbit(-20)),
        ("pan_r20", pan(20, back=b)), ("pan_l20", pan(-20, back=b)),
        ("orbit_r30", orbit(30, back=b * 0.5)), ("orbit_l30", orbit(-30, back=b * 0.5)),
        ("high", orbit(0, back=b * 0.5, up=0.35, pitch=-8)), ("low", orbit(0, back=b * 0.5, up=-0.3, pitch=6)),
        ("pan_r35", pan(35, back=b)), ("pan_l35", pan(-35, back=b)),
        ("orbit_r40", orbit(40, back=b)), ("orbit_l40", orbit(-40, back=b)),
        ("pan_up", pan(0, back=b, pitch=18)), ("pan_down", pan(0, back=b, pitch=-15)),
        ("closer", orbit(0, back=-0.3 * focus)),
    ]
    n = int(os.environ.get("AIRDROP_AI_VIEWS", len(plan)))
    return [View(name, M) for name, M in plan[:n]]


# ---------------------------------------------------------------------------------------------
# Point cloud rendering (z-buffered splatting, numpy)
# ---------------------------------------------------------------------------------------------
def render_points(P: np.ndarray, C: np.ndarray, S: np.ndarray, w2c: np.ndarray, K: Intrinsics, H: int, W: int):
    """Returns (rgb uint8, depth float32 (0 = empty), hit mask) of the cloud seen from ``w2c``."""
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    ok = z > 0.05
    Pc, z, Cv, Sv = Pc[ok], z[ok], C[ok], S[ok]
    u = K.fx * Pc[:, 0] / z + K.cx
    v = K.fy * Pc[:, 1] / z + K.cy
    inside = (u > -3) & (u < W + 3) & (v > -3) & (v < H + 3)
    u, v, z, Cv, Sv = u[inside], v[inside], z[inside], Cv[inside], Sv[inside]
    half = np.clip(np.round(0.5 * Sv * K.fx / z), 0, 2).astype(np.int32)  # footprint half-width in px
    ui, vi = np.round(u).astype(np.int32), np.round(v).astype(np.int32)
    pix_l, z_l, src_l = [], [], []
    idx_all = np.arange(len(z))
    for h in range(3):
        sel = idx_all[half >= h] if h else idx_all
        if not len(sel):
            continue
        offs = [(dx, dy) for dx in range(-h, h + 1) for dy in range(-h, h + 1) if max(abs(dx), abs(dy)) == h]
        for dx, dy in offs:
            uu, vv = ui[sel] + dx, vi[sel] + dy
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            pix_l.append(vv[m] * W + uu[m])
            z_l.append(z[sel][m])
            src_l.append(sel[m])
    rgb = np.zeros((H * W, 3), np.uint8)
    depth = np.zeros(H * W, np.float32)
    if pix_l:
        pix, zz, src = np.concatenate(pix_l), np.concatenate(z_l), np.concatenate(src_l)
        order = np.lexsort((zz, pix))  # by pixel, nearest first
        pix, zz, src = pix[order], zz[order], src[order]
        first = np.ones(len(pix), bool)
        first[1:] = pix[1:] != pix[:-1]
        rgb[pix[first]] = Cv[src[first]]
        depth[pix[first]] = zz[first]
    rgb, depth = rgb.reshape(H, W, 3), depth.reshape(H, W)
    return rgb, depth, depth > 0


def close_cracks(rgb: np.ndarray, depth: np.ndarray, hit: np.ndarray):
    """Fill pinholes between splats (not real holes) so only true disocclusions get inpainted."""
    k = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    crack = closed & ~hit
    if crack.any():
        m = crack.astype(np.uint8) * 255
        rgb = cv2.inpaint(rgb, m, 3, cv2.INPAINT_TELEA)
        dmax = cv2.dilate(np.where(hit, depth, 0).astype(np.float32), k)  # farthest neighbour; good enough
        dmin = -cv2.dilate(np.where(hit, -depth, -1e6).astype(np.float32), k)
        depth = np.where(crack, np.where(dmin < 1e5, dmin, dmax), depth).astype(np.float32)
    return rgb, depth, closed


# ---------------------------------------------------------------------------------------------
# Inpainting
# ---------------------------------------------------------------------------------------------
# GPUs whose fp16 Stable Diffusion output turns into NaN (black images): Turing chips without tensor
# cores (TU116/TU117: GTX 16xx, T400/T600/T1000, MX450). They need full precision.
_FP16_BROKEN = ("GTX 16", "T400", "T600", "T1000", "MX450", "MX550")


class Inpainter:
    def __init__(self, progress: ProgressFn) -> None:
        self.fake = os.environ.get("AIRDROP_AI_FAKE") == "1"
        self.name = "OpenCV inpainting (fake AI, test mode)"
        self.pipe = None
        self.failures = 0
        self.progress = progress
        if self.fake:
            return
        import torch

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        prec = os.environ.get("AIRDROP_AI_PRECISION", "auto")
        if prec == "auto":
            gpu = torch.cuda.get_device_name(0) if self.dev == "cuda" else ""
            prec = "fp32" if (self.dev != "cuda" or any(k in gpu for k in _FP16_BROKEN)) else "fp16"
        self._load(prec)

    def _load(self, prec: str) -> None:
        torch = self.torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

        self.close()
        self.prec = prec
        dtype = torch.float16 if prec == "fp16" else torch.float32
        last: Exception | None = None
        pipe = None
        for mid in [m for m in INPAINT_MODELS if m]:
            self.progress(9, f"Loading AI inpainting model {mid} ({prec}; first run downloads ~2 GB)")
            # The fp16 files are also fine for fp32 (upcast on load), so nothing is downloaded twice.
            for variant in ("fp16", None):
                try:
                    pipe = StableDiffusionInpaintPipeline.from_pretrained(
                        mid, torch_dtype=dtype, variant=variant, safety_checker=None, requires_safety_checker=False)
                    break
                except Exception as exc:  # noqa: BLE001 - try the next variant / model
                    last, pipe = exc, None
            if pipe is not None:
                self.name = f"{mid} ({prec})"
                break
        if pipe is None:
            raise RuntimeError(f"No inpainting model could be loaded: {last}")
        # DPM-Solver++ gives in ~20 steps what the default scheduler needs ~30-50 for.
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        if self.dev == "cuda":
            if prec == "fp16":
                # 4 GB card: keep only the active sub-model on the GPU.
                pipe.enable_model_cpu_offload()
            else:
                # fp32 UNet (3.4 GB) does not fit next to Windows on a 4 GB card: stream it layer by layer.
                pipe.enable_sequential_cpu_offload()
            pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            else:  # diffusers >= 0.4x moved it to the VAE
                pipe.vae.enable_slicing()
        else:
            pipe = pipe.to(self.dev)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def _run(self, rgb: np.ndarray, mask: np.ndarray, prompt: str, seed: int, steps: int) -> np.ndarray | None:
        H, W = rgb.shape[:2]
        from PIL import Image

        gen = self.torch.Generator("cpu").manual_seed(seed)
        out = self.pipe(prompt=prompt, negative_prompt=NEGATIVE_PROMPT, image=Image.fromarray(rgb),
                        mask_image=Image.fromarray(mask.astype(np.uint8) * 255), height=H, width=W,
                        num_inference_steps=steps, guidance_scale=7.0, generator=gen, output_type="np").images[0]
        out = np.asarray(out, dtype=np.float32)
        # NaN (fp16 overflow) or an all-black painted area means the model failed.
        if not np.isfinite(out).all() or float(out[mask].max(initial=0.0)) < 0.02:
            return None
        img = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LANCZOS4)
        return img

    def __call__(self, rgb: np.ndarray, mask: np.ndarray, prompt: str, seed: int, steps: int) -> np.ndarray:
        if self.fake:
            return cv2.inpaint(rgb, mask.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
        img = self._run(rgb, mask, prompt, seed, steps)
        if img is None and self.prec == "fp16":
            log.warning("fp16 inpainting produced NaN/black output; switching to fp32")
            self._load("fp32")
            img = self._run(rgb, mask, prompt, seed, steps)
        if img is None:  # never leave black holes: fall back to classic inpainting for this view
            self.failures += 1
            log.warning("AI inpainting failed for this view; using OpenCV inpainting")
            img = cv2.inpaint(rgb, mask.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
        return img

    def close(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            gc.collect()
            self.torch.cuda.empty_cache()


def align_depth(pred: np.ndarray, ref: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Scale (and small shift) the new view's predicted depth to agree with the rendered depth."""
    m = known & (ref > 0) & (pred > 0)
    if m.sum() < 200:
        return pred
    r = np.log(ref[m]) - np.log(pred[m])
    s = float(np.exp(np.median(r)))
    return (pred * s).astype(np.float32)


# ---------------------------------------------------------------------------------------------
def run_ai_photo(image_path: Path, out_path: Path, progress: ProgressFn, prompt: str | None = None) -> ReconstructionResult:
    prompt = prompt or os.environ.get("AIRDROP_AI_PROMPT") or DEFAULT_PROMPT
    steps = int(os.environ.get("AIRDROP_AI_STEPS", "20"))
    progress(2, "Loading image")
    rgb0, hfov = load_image(image_path, settings.photo_max_side)
    H, W = (rgb0.shape[0] // 8) * 8, (rgb0.shape[1] // 8) * 8  # Stable Diffusion needs multiples of 8
    rgb0 = cv2.resize(rgb0, (W, H), interpolation=cv2.INTER_AREA)
    K = Intrinsics.from_hfov(W, H, hfov)

    progress(4, "Loading depth model")
    estimator, warning = get_depth_estimator()
    warnings = [warning] if warning else []
    d0 = estimator.predict(rgb0, K.fx)
    valid0 = depth_edge_mask(d0, settings.edge_threshold) & (d0 > 0.1) & (d0 < settings.max_depth_m)
    P0 = unproject(d0, K)
    cloud_p = [P0[valid0]]
    cloud_c = [rgb0[valid0]]
    cloud_s = [(1.6 * d0 / K.fx)[valid0]]
    centre = d0[H // 4: 3 * H // 4, W // 4: 3 * W // 4]
    focus = float(np.clip(np.median(centre), 1.0, 4.0))

    inpaint = Inpainter(progress)
    views = camera_path(focus)
    frames, depths, poses = [rgb0], [d0], [np.eye(4)]
    sheet = [rgb0]
    live_dir = out_path.with_name(f"{out_path.stem}_views")  # each AI view is saved as soon as it is painted
    live_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = 10.0, 60.0
    for i, view in enumerate(views):
        progress(lo + (hi - lo) * i / len(views), f"AI view {i + 1}/{len(views)} ({view.name}): painting hidden areas")
        w2c = np.linalg.inv(view.c2w)
        P, C, S = np.concatenate(cloud_p), np.concatenate(cloud_c), np.concatenate(cloud_s)
        r_rgb, r_d, hit = render_points(P, C, S, w2c, K, H, W)
        r_rgb, r_d, known = close_cracks(r_rgb, r_d, hit)
        holes = ~known
        frac = float(holes.mean())
        if frac > 0.002:
            mask = cv2.dilate(holes.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            src = np.where(holes[..., None], 127, r_rgb).astype(np.uint8)
            painted = inpaint(src, mask, prompt, seed=1000 + i, steps=steps)
            soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)[..., None]
            soft = np.maximum(soft, holes[..., None].astype(np.float32))
            img = (r_rgb * (1 - soft) + painted * soft).clip(0, 255).astype(np.uint8)
            pred = estimator.predict(img, K.fx)
            new_d = align_depth(pred, r_d, known & ~mask)
            depth = np.where(known, r_d, new_d).astype(np.float32)
            add = holes & depth_edge_mask(depth, settings.edge_threshold) & (depth > 0.1) & (depth < settings.max_depth_m)
            Pw = unproject(depth, K)[add] @ view.c2w[:3, :3].T + view.c2w[:3, 3]
            cloud_p.append(Pw.astype(np.float32))
            cloud_c.append(img[add])
            cloud_s.append((1.6 * depth / K.fx)[add])
        else:
            img, depth = r_rgb, r_d
        log.info("AI view %s: %.1f%% painted", view.name, 100 * frac)
        frames.append(img)
        depths.append(depth)
        poses.append(view.c2w)
        sheet.append(img)
        cv2.imwrite(str(live_dir / f"{i + 1:02d}_{view.name}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    inpaint.close()
    if inpaint.failures:
        warnings.append(f"AI inpainting failed in {inpaint.failures} view(s); those holes were filled by simple smearing.")

    views_jpg = out_path.with_name(f"{out_path.stem}_views.jpg")
    _contact_sheet(sheet, views_jpg)
    P, C, S = np.concatenate(cloud_p), np.concatenate(cloud_c), np.concatenate(cloud_s)
    extra_common = {"ai_views": len(views), "ai_model": inpaint.name, "ai_prompt": prompt,
                    "views_preview": f"/outputs/{views_jpg.name}", "anchor": "camera", "hfov_deg": round(hfov, 1)}

    if splat_python() is not None:
        progress(60, f"Training Gaussian splats from the photo + {len(views)} AI views")
        work = out_path.parent / f"{out_path.stem}_splat"
        weights = [6.0] + [1.0] * len(views)  # the real photo is the reference
        res = train_splats(work, frames, depths, poses, K, progress, 60, 98,
                           meta_extra={"known_poses": True, "weights": weights})
        if res and "error" not in res:
            npz = np.load(res["points_path"])
            pts, cols, sizes = npz["points"], npz["colors"], npz["sizes"]
            write_ply(out_path, pts, cols, comments=["Physical AirDrop AI views (Gaussian splats)"], sizes=sizes)
            splat_out = out_path.with_suffix(".splat")
            shutil.copyfile(res["splat_path"], splat_out)
            shutil.rmtree(work, ignore_errors=True)
            progress(100, "Done")
            return ReconstructionResult(
                out_path, len(pts), point_size=float(np.median(sizes)) if len(sizes) else 0.01,
                method=f"photo + AI views: Gaussian splats, {res['gaussians']:,} Gaussians ({inpaint.name})",
                warnings=warnings + ["Everything that was not visible in the photo was invented by AI."],
                extra={**extra_common, "camera_height": round(res["camera_height"], 3), "splat_url": f"/outputs/{splat_out.name}",
                       "gaussians": res["gaussians"], "splat_seconds": res["seconds"], "peak_vram_mb": res.get("peak_vram_mb"),
                       "floor_plane_found": res.get("floor_plane_found")})
        warnings.append("Gaussian splat training failed" + (f" ({res['error']})" if res else "") + "; showing points.")

    progress(90, "Levelling the point cloud onto the floor")
    pts, floor_found, cam_pos, cam_fwd = align_to_floor(cv_to_three(P), anchor="camera", return_camera=True)
    if len(pts) > settings.max_points:
        idx = np.random.default_rng(0).choice(len(pts), settings.max_points, replace=False)
        pts, C, S = pts[idx], C[idx], S[idx]
    write_ply(out_path, pts, C, comments=["Physical AirDrop AI views (points)"], sizes=S.astype(np.float32))
    progress(100, "Done")
    return ReconstructionResult(
        out_path, len(pts), point_size=float(np.median(S)), method=f"photo + AI views: points ({inpaint.name})",
        warnings=warnings, extra={**extra_common, "camera_height": round(float(cam_pos[1]), 3),
                                  "camera_forward": [round(float(v), 4) for v in cam_fwd], "floor_plane_found": floor_found})


def _contact_sheet(images: list[np.ndarray], path: Path, cols: int = 5) -> None:
    h, w = images[0].shape[:2]
    th, tw = h // 3, w // 3
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * th, cols * tw, 3), 255, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]):
        log.warning("could not write %s", path)
