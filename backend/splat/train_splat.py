"""Train a 3D Gaussian Splatting scene from video keyframes (runs in the separate .venv-splat).

Called by the backend (app/pipelines/splat_runner.py) as a subprocess:

    python splat/train_splat.py WORKDIR

WORKDIR (written by the backend) contains:
    frames/NN.png       RGB keyframes
    depth_NN.npy        metric depth per keyframe (Depth-Anything-V2), same size as the frame
    pnp_poses.npy       (N,4,4) camera->world poses from the backend's PnP chain (NaN = unregistered)
    meta.json           {"fx","fy","cx","cy","width","height","iterations","max_side","max_points"}

Outputs in WORKDIR:
    scene.splat         antimatter15 .splat (32 B/splat): metric, three.js frame (+Y up, floor at y=0,
                        first camera at x=z=0), ready for the phone
    points.npz          centres/colours/sizes of the same Gaussians, for the particle transition
    result.json         stats

Progress is printed as lines "PROGRESS <0-100> <message>" on stdout.

Pipeline: COLMAP (pycolmap, SIFT + exhaustive matching + incremental mapping) for accurate poses and
focal length -> metric scale from the depth maps -> dense init by unprojecting the depth maps with
the COLMAP poses -> floor levelling (cameras are moved into the final frame before training, so the
trained Gaussians need no rotation afterwards) -> gsplat training with densification.
If COLMAP registers fewer than 3 frames, the backend's PnP poses are used instead.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path

import os

import cv2
import numpy as np

try:  # torch/gsplat are only needed for training (SPLAT_DRY=1 stops before it)
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pipelines.geometry import _rotation_between, fit_floor_plane  # noqa: E402  (numpy + cv2 only)

C0 = 0.28209479177387814  # SH band-0 constant


def progress(pct: float, msg: str) -> None:
    print(f"PROGRESS {pct:.0f} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Poses
# ---------------------------------------------------------------------------------------------
def run_colmap(work: Path, names: list[str]):
    """Returns (dict name -> world->cam 4x4, K 3x3, sparse points (M,3)) or None."""
    try:
        import pycolmap
    except Exception as exc:  # noqa: BLE001
        print(f"pycolmap unavailable: {exc}", flush=True)
        return None
    cdir = work / "colmap"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir()
    db = cdir / "database.db"
    img_dir = work / "frames"
    try:
        progress(5, "COLMAP: extracting features")
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_PINHOLE"
        try:
            pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader)
        except TypeError:
            pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, camera_model="SIMPLE_PINHOLE")
        progress(10, "COLMAP: matching frames")
        pycolmap.match_exhaustive(db)
        progress(14, "COLMAP: solving camera poses")
        maps = pycolmap.incremental_mapping(db, img_dir, cdir)
    except Exception as exc:  # noqa: BLE001
        print(f"COLMAP failed: {exc}", flush=True)
        return None
    if not maps:
        return None
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    poses = {}
    K = None
    for img in rec.images.values():
        cfw = img.cam_from_world
        if callable(cfw):
            cfw = cfw()
        M = np.eye(4)
        M[:3, :4] = np.asarray(cfw.matrix())
        poses[img.name] = M
        if K is None:
            K = np.asarray(rec.cameras[img.camera_id].calibration_matrix(), dtype=np.float64)
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64).reshape(-1, 3)
    print(f"COLMAP registered {len(poses)}/{len(names)} frames, {len(pts)} sparse points", flush=True)
    if len(poses) < 3:
        return None
    return poses, K, pts


def metric_scale(w2c: dict[str, np.ndarray], K: np.ndarray, sparse: np.ndarray, depths: dict[str, np.ndarray]) -> float:
    """COLMAP units -> metres: median ratio of model depth to COLMAP depth at the sparse points."""
    ratios = []
    for name, M in w2c.items():
        d = depths[name]
        h, w = d.shape
        Xc = (M[:3, :3] @ sparse.T).T + M[:3, 3]
        z = Xc[:, 2]
        ok = z > 1e-6
        uv = (K @ Xc[ok].T).T
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        dz = d[v[inside].astype(int), u[inside].astype(int)]
        good = (dz > 0.1) & (dz < 30)
        ratios.append(dz[good] / z[ok][inside][good])
    r = np.concatenate(ratios) if ratios else np.array([])
    return float(np.median(r)) if len(r) > 20 else 1.0


# ---------------------------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------------------------
def _gauss_window(size: int = 11, sigma: float = 1.5, device="cpu"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    return g.expand(3, 1, size, size).contiguous()


def ssim(a, b, win):
    """a, b: (1,3,H,W) in [0,1]."""
    pad = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=pad, groups=3)
    mu_b = F.conv2d(b, win, padding=pad, groups=3)
    s_aa = F.conv2d(a * a, win, padding=pad, groups=3) - mu_a**2
    s_bb = F.conv2d(b * b, win, padding=pad, groups=3) - mu_b**2
    s_ab = F.conv2d(a * b, win, padding=pad, groups=3) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2))
    return m.mean()


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------
def write_splat(path: Path, means, scales, quats, opac, rgb) -> None:
    """antimatter15 .splat: pos f32x3, scale f32x3, rgba u8x4, rot u8x4 (w,x,y,z)."""
    n = len(means)
    order = np.argsort(-(np.prod(scales, axis=1) * opac))  # big/opaque first (helps progressive loading)
    buf = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    buf["p"] = means[order]
    buf["s"] = scales[order]
    buf["c"][:, :3] = np.clip(rgb[order] * 255, 0, 255).astype(np.uint8)
    buf["c"][:, 3] = np.clip(opac[order] * 255, 0, 255).astype(np.uint8)
    q = quats[order] / np.linalg.norm(quats[order], axis=1, keepdims=True)
    buf["r"] = np.clip(q * 128 + 128, 0, 255).astype(np.uint8)
    path.write_bytes(buf.tobytes())


# ---------------------------------------------------------------------------------------------
def main(work: Path) -> None:
    t0 = time.time()
    meta = json.loads((work / "meta.json").read_text())
    names = sorted(p.name for p in (work / "frames").glob("*.png"))
    images = {n: cv2.cvtColor(cv2.imread(str(work / "frames" / n)), cv2.COLOR_BGR2RGB) for n in names}
    depths = {n: np.load(work / f"depth_{Path(n).stem}.npy").astype(np.float32) for n in names}
    H, W = images[names[0]].shape[:2]

    # known_poses: the poses are exact (AI views rendered from known cameras), so skip COLMAP.
    col = None if meta.get("known_poses") else run_colmap(work, names)
    if col is not None:
        w2c, K, sparse = col
        s = metric_scale(w2c, K, sparse, depths)
        for M in w2c.values():
            M[:3, 3] *= s
        method = f"COLMAP ({len(w2c)} views, scale {s:.3f})"
    else:
        if not meta.get("known_poses"):
            progress(15, "COLMAP failed; using the backend's camera poses")
        pnp = np.load(work / "pnp_poses.npy")
        w2c = {n: np.linalg.inv(pnp[i]) for i, n in enumerate(names) if np.isfinite(pnp[i]).all()}
        K = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]], dtype=np.float64)
        method = f"{'known' if meta.get('known_poses') else 'PnP'} poses ({len(w2c)} views)"
    if len(w2c) < 2:
        raise RuntimeError("Fewer than 2 registered views")
    used = [n for n in names if n in w2c]

    # Anchor: first registered camera = origin, cv -> three (y up, z towards viewer).
    # Orientation: "up" is the average up direction of all cameras (people hold the phone roughly
    # upright, even if the first frame is tilted); forward is the first camera's view, levelled.
    # The first camera's position is the origin (you stand where filming started).
    c2ws = [np.linalg.inv(w2c[n]) for n in used]
    up = np.mean([c[:3, :3] @ np.array([0.0, -1.0, 0.0]) for c in c2ws], axis=0)
    up /= np.linalg.norm(up)
    fwd = c2ws[0][:3, :3] @ np.array([0.0, 0.0, 1.0])
    fwd = fwd - up * float(fwd @ up)
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.cross(up, [1.0, 0.0, 0.0])
    fwd /= np.linalg.norm(fwd)
    z_ax = -fwd  # three.js: the camera looks down -Z
    x_ax = np.cross(up, z_ax)
    Rw = np.stack([x_ax, up, z_ax])  # rows: world -> three axes
    to_ref = np.eye(4)
    to_ref[:3, :3] = Rw
    to_ref[:3, 3] = -Rw @ c2ws[0][:3, 3]  # world -> three frame, origin at the first camera

    # Dense init: unproject each depth map (scaled to agree with the poses) into the reference frame.
    progress(20, "Building initial Gaussians from depth")
    init_p, init_c, init_s = [], [], []
    fx = K[0, 0]
    stride = 4
    for n in used:
        d = depths[n]
        c2w = to_ref @ np.linalg.inv(w2c[n])
        vv, uu = np.mgrid[0:H:stride, 0:W:stride]
        z = d[vv, uu]
        ok = (z > 0.1) & (z < 20)
        x = (uu[ok] - K[0, 2]) / fx * z[ok]
        y = (vv[ok] - K[1, 2]) / K[1, 1] * z[ok]
        Pc = np.stack([x, y, z[ok]], 1)
        init_p.append((c2w[:3, :3] @ Pc.T).T + c2w[:3, 3])
        init_c.append(images[n][vv[ok], uu[ok]] / 255.0)
        init_s.append(z[ok] / fx * stride * 0.6)
    P = np.concatenate(init_p)
    Cc = np.concatenate(init_c)
    S = np.concatenate(init_s)
    cap = int(meta.get("init_points", 150_000))
    if len(P) > cap:
        idx = np.random.default_rng(0).choice(len(P), cap, replace=False)
        P, Cc, S = P[idx], Cc[idx], S[idx]

    # Floor levelling (same idea as app.pipelines.geometry.align_to_floor with anchor="camera").
    R = np.eye(3)
    plane = fit_floor_plane(P, np.random.default_rng(0))
    if plane is not None:
        R = _rotation_between(plane[0], np.array([0.0, 1.0, 0.0]))
    Pl = P @ R.T
    # Floor height from the ground near where filming started (far-away terrain, depth noise or
    # stray points must not decide it). The phone is held at roughly chest height, so anything far
    # outside 0.8-2.2 m below the first camera is treated as a failed estimate.
    near = np.hypot(Pl[:, 0], Pl[:, 2]) < 6.0
    floor_y = float(np.percentile(Pl[near, 1] if near.sum() > 500 else Pl[:, 1], 3))
    if not 0.8 <= -floor_y <= 2.2:
        print(f"floor estimate {-floor_y:.2f} m below the camera is implausible; using 1.5 m", flush=True)
        floor_y = -1.5
    A = np.eye(4)
    A[:3, :3] = R
    A[1, 3] = -floor_y
    final = A @ to_ref  # world -> final frame
    P = Pl - np.array([0.0, floor_y, 0.0])
    cam_height = float(-floor_y)
    if os.environ.get("SPLAT_DRY"):
        print(json.dumps({"method": method, "views": len(used), "init": len(P), "cam_height": cam_height,
                          "floor": plane is not None, "focal": float(K[0, 0])}), flush=True)
        return

    dev = torch.device("cuda")
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    # Training images (downscaled for the 4 GB GPU).
    max_side = int(meta.get("max_side", 640))
    sc = min(1.0, max_side / max(W, H))
    tw, th = round(W * sc), round(H * sc)
    Kt = K.copy()
    Kt[:2] *= sc
    gts, viewmats = [], []
    for n in used:
        img = cv2.resize(images[n], (tw, th), interpolation=cv2.INTER_AREA) if sc < 1 else images[n]
        gts.append(torch.from_numpy(img).float().div(255).to(dev))
        # world->cam for the final frame: cam_from_final = w2c @ inv(final)
        viewmats.append(torch.from_numpy(w2c[n] @ np.linalg.inv(final)).float().to(dev))
    Ks = torch.from_numpy(Kt).float().to(dev)
    cams = torch.stack([torch.from_numpy(np.linalg.inv(w2c[n] @ np.linalg.inv(final))[:3, 3]) for n in used])
    scene_scale = float(max(1.0, (torch.from_numpy(P).float() - cams.mean(0).float()).norm(dim=1).median()))

    N = len(P)
    sh_degree = 1
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(P).float()),
        "scales": torch.nn.Parameter(torch.log(torch.from_numpy(S).float()).unsqueeze(1).repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.5))),
        "sh0": torch.nn.Parameter(((torch.from_numpy(Cc).float() - 0.5) / C0).unsqueeze(1)),
        "shN": torch.nn.Parameter(torch.zeros(N, (sh_degree + 1) ** 2 - 1, 3)),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    iters = int(meta.get("iterations", 4000))
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / iters))
    strategy = DefaultStrategy(refine_start_iter=300, refine_stop_iter=int(iters * 0.7), refine_every=100,
                               reset_every=100_000, grow_grad2d=0.0003, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    win = _gauss_window(device=dev)
    max_gauss = int(meta.get("max_gaussians", 220_000))
    rng = np.random.default_rng(0)
    wts = meta.get("weights")  # optional per-frame sampling weights (e.g. the real photo above AI views)
    p_view = None
    if wts and len(wts) == len(names):
        w_used = np.array([float(wts[names.index(n)]) for n in used])
        p_view = w_used / w_used.sum()

    progress(25, f"Training Gaussian splats ({len(used)} views, {N:,} initial)")
    for step in range(iters):
        i = int(rng.choice(len(used), p=p_view)) if p_view is not None else int(rng.integers(len(used)))
        bg = torch.rand(1, 3, device=dev)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        renders, _, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            colors, viewmats[i][None], Ks[None], tw, th, sh_degree=min(sh_degree, step // 1000),
            packed=False, backgrounds=bg, near_plane=0.05, far_plane=100.0)
        img = renders[0].clamp(0, 1)
        gt = gts[i]
        l1 = (img - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], win))
        # Regularisers against "needles" and haze: penalise very elongated Gaussians (max/min scale
        # above 6) and nudge opacities down so useless floaters get pruned.
        sc = torch.exp(params["scales"])
        ratio = sc.max(dim=1).values / sc.min(dim=1).values.clamp_min(1e-8)
        loss = loss + 0.05 * F.relu(ratio - 6.0).mean() + 2e-4 * torch.sigmoid(params["opacities"]).mean()
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()
        if len(params["means"]) < max_gauss:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        elif step % 500 == 0 and step < iters * 0.9:
            # Over budget: drop the least opaque Gaussians (phones render ~200k comfortably).
            with torch.no_grad():
                n_drop = len(params["means"]) - int(max_gauss * 0.9)
                order = torch.argsort(params["opacities"])
                mask = torch.ones(len(params["means"]), dtype=torch.bool, device=dev)
                mask[order[:n_drop]] = False
            from gsplat.strategy.ops import remove
            remove(params=params, optimizers=optimizers, state=state, mask=~mask)
        if step % 100 == 0:
            progress(25 + 70 * step / iters, f"Training splats {step}/{iters} · {len(params['means']):,} Gaussians · loss {loss.item():.3f}")

    progress(96, "Writing splats")
    with torch.no_grad():
        means = params["means"].cpu().numpy()
        scales = torch.exp(params["scales"]).cpu().numpy()
        quats = F.normalize(params["quats"], dim=1).cpu().numpy()
        opac = torch.sigmoid(params["opacities"]).cpu().numpy()
        rgb = np.clip(0.5 + C0 * params["sh0"][:, 0].cpu().numpy(), 0, 1)
    keep = (opac > 0.05) & np.isfinite(means).all(1) & (scales.max(1) < 2.0)
    if keep.sum() > max_gauss:  # final budget: most opaque first
        thr = np.sort(opac[keep])[-max_gauss]
        keep &= opac >= thr
    means, scales, quats, opac, rgb = means[keep], scales[keep], quats[keep], opac[keep], rgb[keep]
    write_splat(work / "scene.splat", means, scales, quats, opac, rgb)
    vis = opac > 0.3
    mp = min(int(meta.get("max_points", 450_000)), 150_000)
    idx = np.flatnonzero(vis)
    if len(idx) > mp:
        idx = rng.choice(idx, mp, replace=False)
    sizes = np.clip(2.5 * np.exp(np.log(scales[idx]).mean(1)), 0.002, 0.08)
    np.savez(work / "points.npz", points=means[idx].astype(np.float32), colors=(rgb[idx] * 255).astype(np.uint8),
             sizes=sizes.astype(np.float32))
    (work / "result.json").write_text(json.dumps({
        "gaussians": int(len(means)), "views": len(used), "poses": method, "camera_height": cam_height,
        "floor_plane_found": plane is not None, "iterations": iters, "seconds": round(time.time() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20)}))
    progress(100, "Done")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
