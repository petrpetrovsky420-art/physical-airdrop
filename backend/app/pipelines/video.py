"""Pipeline B: short video -> sharp keyframes -> fused multi-view coloured point cloud.

Strategy
--------
1. Two-pass keyframe selection: score every frame by variance of the Laplacian (sharpness),
   split the clip into N temporal bins (12-20) and keep the sharpest frame in each bin,
   dropping bins that are clearly motion-blurred.
2. If DUSt3R is installed (``pip install`` it from github.com/naver/dust3r) it is used for
   feed-forward multi-view reconstruction (scale fixed with metric depth). This path is optional.
3. Default, dependency-free fallback ("depth-aligned PnP fusion"):
   * metric depth for each keyframe (Depth-Anything-V2, or heuristic fallback),
   * ORB features matched between consecutive keyframes,
   * the previous frame's matched pixels are lifted to 3D with its depth, and the new
     camera pose is solved with PnP + RANSAC (metric, no scale ambiguity),
   * each new depth map is rescaled to agree with the PnP geometry (per-frame scale drift fix),
   * all keyframes are unprojected into the world frame and voxel-fused (1 cm).
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from ..ply import write_ply
from .base import ProgressFn, ReconstructionResult
from .depth import DepthEstimator, get_depth_estimator
from .splat_runner import splat_python, train_splats
from .geometry import (Intrinsics, align_to_floor, cv_to_three, depth_edge_mask, limit_points, unproject,
                       voxel_downsample)

log = logging.getLogger(__name__)


def _resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def select_keyframes(video_path: Path, min_k: int, max_k: int, max_side: int,
                     progress: ProgressFn | None = None) -> list[np.ndarray]:
    """Return sharp, temporally spread RGB keyframes (uint8, resized to ``max_side``)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the video (unsupported codec?)")
    scores: list[float] = []
    total_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(_resize_max(frame, 320), cv2.COLOR_BGR2GRAY)
        scores.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        if progress and total_hint and len(scores) % 15 == 0:
            progress(2 + 8 * min(1.0, len(scores) / total_hint), f"Scoring frame sharpness ({len(scores)}/{total_hint})")
    cap.release()
    n = len(scores)
    if n == 0:
        raise RuntimeError("Video contains no decodable frames")

    k = int(np.clip(n // 4, min_k, max_k))
    k = min(k, n)
    bins = np.array_split(np.arange(n), k)
    s = np.asarray(scores)
    blur_floor = 0.35 * float(np.median(s))
    chosen = sorted({int(b[np.argmax(s[b])]) for b in bins if len(b) and s[b].max() >= blur_floor})
    if len(chosen) < 2:
        chosen = sorted(set(np.argsort(s)[-min(k, n):].tolist()))

    frames: list[np.ndarray] = []
    want = set(chosen)
    cap = cv2.VideoCapture(str(video_path))
    idx = 0
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in want:
            frames.append(cv2.cvtColor(_resize_max(frame, max_side), cv2.COLOR_BGR2RGB))
            want.discard(idx)
        idx += 1
    cap.release()
    return frames


def _match(orb: cv2.ORB, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for pair in matcher.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    return pa, pb


def estimate_poses(frames: list[np.ndarray], depths: list[np.ndarray], K: Intrinsics,
                   progress: ProgressFn | None = None) -> list[np.ndarray | None]:
    """Chain PnP poses (camera->world 4x4, cv frame). Rescales ``depths`` in place for consistency."""
    orb = cv2.ORB_create(nfeatures=4000)
    Km = K.matrix()
    poses: list[np.ndarray | None] = [np.eye(4)] + [None] * (len(frames) - 1)
    ref = 0
    for k in range(1, len(frames)):
        if progress:
            progress(55 + 25 * k / len(frames), f"Solving camera pose {k + 1}/{len(frames)}")
        pa, pb = _match(orb, frames[ref], frames[k])
        if len(pa) < 30:
            log.info("frame %d: only %d matches, skipped", k, len(pa))
            continue
        d_ref = depths[ref]
        h, w = d_ref.shape
        ua = np.clip(pa[:, 0].round().astype(int), 0, w - 1)
        va = np.clip(pa[:, 1].round().astype(int), 0, h - 1)
        z = d_ref[va, ua]
        ok = (z > 0.1) & (z < settings.max_depth_m) & depth_edge_mask(d_ref, settings.edge_threshold)[va, ua]
        if ok.sum() < 20:
            continue
        x_cam = np.stack([(pa[ok, 0] - K.cx) / K.fx * z[ok], (pa[ok, 1] - K.cy) / K.fy * z[ok], z[ok]], 1)
        T = poses[ref]
        x_world = (T[:3, :3] @ x_cam.T).T + T[:3, 3]
        found, rvec, tvec, inliers = cv2.solvePnPRansac(
            x_world.astype(np.float64), pb[ok].astype(np.float64), Km, None,
            iterationsCount=300, reprojectionError=4.0, confidence=0.999)
        if not found or inliers is None or len(inliers) < 15:
            log.info("frame %d: PnP failed", k)
            continue
        R, _ = cv2.Rodrigues(rvec)
        inl = inliers[:, 0]
        # Depth-scale correction: make frame k's depth agree with the PnP geometry.
        z_geo = (R @ x_world[inl].T + tvec).T[:, 2]
        ub = np.clip(pb[ok][inl, 0].round().astype(int), 0, w - 1)
        vb = np.clip(pb[ok][inl, 1].round().astype(int), 0, h - 1)
        z_pred = depths[k][vb, ub]
        good = (z_geo > 0.1) & (z_pred > 0.1)
        if good.sum() >= 10:
            depths[k] = depths[k] * float(np.clip(np.median(z_geo[good] / z_pred[good]), 0.5, 2.0))
        world_to_cam = np.eye(4)
        world_to_cam[:3, :3], world_to_cam[:3, 3] = R, tvec[:, 0]
        poses[k] = np.linalg.inv(world_to_cam)
        ref = k
    return poses


def fuse(frames: list[np.ndarray], depths: list[np.ndarray], poses: list[np.ndarray | None],
         K: Intrinsics, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    all_p, all_c = [], []
    for rgb, d, T in zip(frames, depths, poses):
        if T is None:
            continue
        valid = depth_edge_mask(d, settings.edge_threshold) & (d > 0.1) & (d < settings.max_depth_m)
        sub = np.zeros_like(valid)
        sub[::stride, ::stride] = True
        valid &= sub
        p = unproject(d, K)[valid]
        all_p.append((T[:3, :3] @ p.T).T + T[:3, 3])
        all_c.append(rgb[valid])
    return np.concatenate(all_p).astype(np.float32), np.concatenate(all_c)


def _try_dust3r(frames: list[np.ndarray], estimator: DepthEstimator, K: Intrinsics,
                progress: ProgressFn) -> tuple[np.ndarray, np.ndarray] | None:
    """Optional DUSt3R path. Returns cv-frame (points, colours) or None if unavailable/failed."""
    try:
        import importlib.util
        if importlib.util.find_spec("dust3r") is None:
            return None
        import tempfile

        import torch
        from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
        from dust3r.image_pairs import make_pairs
        from dust3r.inference import inference
        from dust3r.model import AsymmetricCroCo3DStereo
        from dust3r.utils.image import load_images

        from ..device import detect_device
        device = detect_device().device
        progress(30, "Running DUSt3R multi-view reconstruction")
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, f in enumerate(frames):
                p = f"{tmp}/{i:03d}.png"
                cv2.imwrite(p, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                paths.append(p)
            model = AsymmetricCroCo3DStereo.from_pretrained("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt").to(device)
            imgs = load_images(paths, size=512)
            pairs = make_pairs(imgs, scene_graph="swin-4", prefilter=None, symmetrize=True)
            out = inference(pairs, model, device, batch_size=1)
            scene = global_aligner(out, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
            scene.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01)
            pts3d = [p.detach().cpu().numpy() for p in scene.get_pts3d()]
            masks = [m.detach().cpu().numpy() for m in scene.get_masks()]
            cols = [np.clip(im * 255, 0, 255).astype(np.uint8) for im in scene.imgs]
            cam0 = scene.get_im_poses()[0].detach().cpu().numpy()
        # Metric scale from the depth estimator on frame 0.
        h0, w0 = pts3d[0].shape[:2]
        f0 = cv2.resize(frames[0], (w0, h0))
        metric = estimator.predict(f0, K.fx * w0 / frames[0].shape[1])
        world_to_cam0 = np.linalg.inv(cam0)
        p0 = pts3d[0].reshape(-1, 3) @ world_to_cam0[:3, :3].T + world_to_cam0[:3, 3]
        ratio = metric.reshape(-1) / np.maximum(p0[:, 2], 1e-6)
        scale = float(np.median(ratio[(p0[:, 2] > 0) & np.isfinite(ratio)]))
        P = np.concatenate([p[m] for p, m in zip(pts3d, masks)]) @ world_to_cam0[:3, :3].T + world_to_cam0[:3, 3]
        C = np.concatenate([c[m] for c, m in zip(cols, masks)])
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return (P * scale).astype(np.float32), C
    except Exception as exc:  # noqa: BLE001 - any failure falls back to PnP fusion
        log.warning("DUSt3R path failed, falling back to PnP fusion: %s", exc)
        return None


def _splat_result(res: dict, out_path: Path, n_frames: int, estimator: DepthEstimator,
                  warnings: list[str]) -> ReconstructionResult:
    """Points for the particle transition + the trained .splat next to the .ply."""
    npz = np.load(res["points_path"])
    pts, cols, sizes = npz["points"], npz["colors"], npz["sizes"]
    write_ply(out_path, pts, cols, comments=["Physical AirDrop video reconstruction (Gaussian splats)"], sizes=sizes)
    splat_out = out_path.with_suffix(".splat")
    shutil.copyfile(res["splat_path"], splat_out)
    shutil.rmtree(Path(res["splat_path"]).parent, ignore_errors=True)
    if not res.get("floor_plane_found", True):
        warnings.append("No floor plane detected; scene placed by its lowest points.")
    return ReconstructionResult(
        out_path, len(pts), point_size=float(np.median(sizes)) if len(sizes) else 0.01,
        method=f"video: Gaussian splats, {res['gaussians']:,} Gaussians ({res['poses']})", warnings=warnings,
        extra={"keyframes": n_frames, "registered_views": res["views"], "floor_plane_found": res.get("floor_plane_found"),
               "neural_depth": estimator.neural, "anchor": "camera", "camera_height": round(res["camera_height"], 3),
               "splat_url": f"/outputs/{splat_out.name}", "gaussians": res["gaussians"],
               "splat_seconds": res["seconds"], "peak_vram_mb": res.get("peak_vram_mb")},
    )


def run_video(video_path: Path, out_path: Path, progress: ProgressFn) -> ReconstructionResult:
    progress(1, "Reading video")
    use_splats = splat_python() is not None
    max_k = max(settings.video_max_keyframes, 40) if use_splats else settings.video_max_keyframes
    frames = select_keyframes(video_path, settings.video_min_keyframes, max_k, settings.photo_max_side, progress)
    if not frames:
        raise RuntimeError("No usable keyframes found")
    h, w = frames[0].shape[:2]
    K = Intrinsics.from_hfov(w, h, settings.default_hfov_deg)
    warnings: list[str] = []

    progress(12, f"Selected {len(frames)} sharp keyframes; loading depth model")
    estimator, warning = get_depth_estimator()
    if warning:
        warnings.append(warning)

    method = ""
    fused = _try_dust3r(frames, estimator, K, progress) if (estimator.neural and not use_splats) else None
    if fused is not None:
        pts_cv, cols = fused
        method = "video: DUSt3R + metric scale"
        posed = len(frames)
    else:
        depths = []
        for i, f in enumerate(frames):
            progress(15 + 40 * i / len(frames), f"Depth for keyframe {i + 1}/{len(frames)}")
            depths.append(estimator.predict(f, K.fx))
        poses = estimate_poses(frames, depths, K, progress)
        posed = sum(p is not None for p in poses)
        if use_splats:
            progress(56, "Training Gaussian splats on the GPU")
            work = out_path.parent / f"{out_path.stem}_splat"
            res = train_splats(work, frames, depths, poses, K, progress, 56, 98)
            if res and "error" not in res:
                return _splat_result(res, out_path, len(frames), estimator, warnings)
            warnings.append("Gaussian splat training failed" + (f" ({res['error']})" if res else "")
                            + "; showing the fused point cloud instead.")
        if posed < 2:
            warnings.append("Could not register enough keyframes (too little texture or motion); using the sharpest frame only.")
        progress(82, f"Fusing {posed} registered views")
        pts_cv, cols = fuse(frames, depths, poses, K)
        method = f"video: depth-aligned PnP fusion ({estimator.name})"

    progress(88, "Voxel fusion and floor levelling")
    pts_cv, cols = voxel_downsample(pts_cv, cols, settings.voxel_size_m)
    pts, floor_found = align_to_floor(cv_to_three(pts_cv), anchor="camera")
    pts, cols = limit_points(pts, cols, settings.max_points)
    if not floor_found:
        warnings.append("No floor plane detected; scene placed by its lowest points.")

    progress(96, "Writing .ply")
    write_ply(out_path, pts, cols, comments=[f"Physical AirDrop video reconstruction ({method})"])
    progress(100, "Done")
    return ReconstructionResult(
        out_path, len(pts), point_size=float(max(settings.voxel_size_m * 1.4, 0.008)), method=method,
        warnings=warnings,
        extra={"keyframes": len(frames), "registered_views": posed, "floor_plane_found": floor_found,
               "neural_depth": estimator.neural},
    )
