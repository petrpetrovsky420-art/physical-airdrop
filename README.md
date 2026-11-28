# Physical AirDrop (Android WebAR prototype)

Turn a **single photo** or a **3–10 s video** into a coloured 3D point cloud on your PC, then
**grab** the floating miniature with a pinch, point your Android phone at the floor and **open
your hand**: neon particles burst across the floor and morph in 1.5 s into the life-size (1:1)
scene, which you can walk around and into.

No headset needed: just an Android phone with Chrome + ARCore and a PC/Mac connected by USB.

```
phone (Chrome, WebXR immersive-ar)  ── USB / adb reverse ──>  PC: FastAPI on https://localhost:8443
  capture photo/video ─── POST /api/reconstruct ──────────>  depth model / multi-view fusion
  progress bar        <── WS /ws/{job_id} (0-100 %) ───────  writes data/outputs/<job>.ply
  load .ply → miniature → pinch → drop on floor → 1:1 scene
```

## Requirements

| | |
|---|---|
| PC / Mac | Python **3.10+**, Node.js **18+**, ~3 GB disk for PyTorch + model |
| GPU (optional) | NVIDIA (CUDA) or Apple Silicon (MPS) is detected automatically; CPU also works (slower photo/video jobs) |
| Phone | Android 8+ with **Chrome** and **Google Play Services for AR** (ARCore) — [supported devices](https://developers.google.com/ar/devices) |
| Cable | USB cable + **USB debugging** enabled on the phone |
| `adb` | Android SDK Platform-Tools ([download](https://developer.android.com/tools/releases/platform-tools)) on your `PATH` |

## Quick start

```bash
# macOS / Linux
./start.sh

# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

The first run creates `backend/.venv`, installs Python + npm dependencies, generates HTTPS
certificates in `/certs`, builds the frontend and starts the server on **port 8443**. Later runs
start in seconds. The depth model (~100 MB) downloads from HuggingFace on the first photo/video job.

Options: `--no-ml` / `-NoML` skips PyTorch (demo mode + heuristic depth only),
`--http` / `-Http` serves plain HTTP for USB use (see step 5), `--dev` / `-Dev` adds the Vite
hot-reload dev server on :5173.

## Connect the Android phone over USB (step by step)

1. **Enable developer options:** Settings → About phone → tap **Build number** 7 times.
2. **Enable USB debugging:** Settings → System → Developer options → **USB debugging** on.
3. **Plug the phone in** and accept the *“Allow USB debugging?”* prompt on the phone
   (tick *Always allow from this computer*). Check on the PC:
   ```bash
   adb devices          # should list your phone as "device" (not "unauthorized")
   ```
4. **Forward the port** (the start script does this automatically if `adb` sees the phone, but
   re-run it after every re-plug):
   ```bash
   adb reverse tcp:8443 tcp:8443
   ```
   Now `localhost:8443` **on the phone** is the server on your PC, through the cable.
5. **Open Chrome on the phone** at **https://localhost:8443**.
   The certificate is self-signed, so Chrome shows a warning once: tap **Advanced → Proceed to
   localhost (unsafe)**.
   *Alternative without any certificate warning:* start with `./start.sh --http` and open
   **http://localhost:8443** — Chrome treats `localhost` as a secure origin, so camera and WebXR work.
6. Make sure **Google Play Services for AR** is installed/updated (Play Store).
7. In the app: pick **Photo**, **Video** or **Instant demo** → wait for the progress bar → **Start AR**
   → allow camera access.

> Over Wi-Fi instead of USB: open `https://<PC-LAN-IP>:8443` (the start script prints the IPs;
> allow Python through the firewall on private networks). To skip the warning, install
> `certs/ca.crt` on the phone: Settings → Security → Encryption & credentials → Install a certificate → CA certificate.

## Using it

1. **Capture:** *Photo* (camera or gallery) or *Video* (3–10 s, move the phone slowly sideways
   around the subject). *Instant demo* builds a procedural park bench in < 1 s, no model needed.
2. **Miniature:** after *Start AR* the scene floats ~50 cm in front of the phone, slowly turning.
3. **Grab:** hold the phone in one hand, put your other hand in front of the rear camera and
   **pinch** thumb + index finger (distance between landmarks 4 and 8 < 0.05). The miniature
   collapses into a glowing neon particle cluster on your fingers.
   *Fallback:* press and hold **Hold to Grab → Release to Drop**.
4. **Aim:** point the phone at the floor until the cyan ring (hit-test reticle) appears.
5. **Drop:** **open your hand** (spread > 0.12) or let go of the button. Particles burst from your
   hand across the floor and morph over 1.5 s (ease-out cubic) into the full-scale scene, colours
   shifting from #00FF88 to the real RGB.
6. **Walk around and inside it.** *Pick up again* (or pinch) collapses it back.

The ✋ pill at the top shows hand-tracking state. If it stays on *looking for hand*, your phone's
Chrome doesn't hand the AR camera image to the page (see *Known limitations*): use the button.

## Phone-only app (no PC) and Wi-Fi to the PC

The frontend also runs **without the PC**. Opened from GitHub Pages (or any HTTPS host), it can be
installed as an app (Chrome menu → *Add to Home screen* / *Install app*).

- **No PC reachable:** photos are turned into 3D **on the phone** (Depth-Anything-V2 small via
  transformers.js, WebGPU when available, otherwise WASM). First use downloads the model (~25-50 MB)
  and caches it. Lower resolution, no background fill. The demo bench works offline. Video needs the PC.
- **PC reachable:** enter its address under *PC server (Wi-Fi)* on the home screen, e.g.
  `https://192.168.1.20:8443`. Full quality, background fill and video are then done on the PC.

Deployment: `.github/workflows/pages.yml` builds `frontend/` and publishes it on every push to
`main` (repo Settings → Pages → Source: *GitHub Actions*).

Wi-Fi setup on the PC (one time):
1. Run the server in HTTPS mode (`start.ps1` / `./start.sh` without `-Http`). The certificate covers
   the PC's LAN IPs.
2. Install the local CA on the phone: open `https://<pc-ip>:8443/ca.crt` (or copy `certs/ca.crt`),
   then Android *Settings → Security → Encryption & credentials → Install a certificate → CA certificate*.
3. Allow inbound TCP 8443 in the PC firewall (private networks).
The backend answers Chrome's Private Network Access preflight, so the Pages app may call the LAN PC.

## Gaussian splats

- **Photos** (PC and phone): every point becomes a soft Gaussian splat in the browser
  ([Spark](https://sparkjs.dev)); the particle effect dissolves into the splats when the scene lands.
- **Video** (PC, NVIDIA GPU): keyframes -> COLMAP poses (pycolmap) -> metric scale from the depth
  model -> dense init from the depth maps -> 3D Gaussian Splatting training with gsplat
  (`backend/splat/train_splat.py`, ~4000 iterations, a few minutes on a 4 GB card). The phone downloads
  a `.splat` file. Without the splat environment, video falls back to the fused point cloud.

The trainer runs in its own Python 3.10 environment because gsplat ships prebuilt Windows CUDA wheels
only for Python 3.10:
```powershell
cd backend
.venv\Scripts\python -m pip install uv
.venv\Scripts\python -m uv venv --python 3.10 .venv-splat
.venv\Scripts\python -m uv pip install --python .venv-splat\Scripts\python.exe torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m uv pip install --python .venv-splat\Scripts\python.exe gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124
.venv\Scripts\python -m uv pip install --python .venv-splat\Scripts\python.exe "numpy<2" opencv-python-headless pycolmap packaging setuptools
```
Settings: `AIRDROP_SPLAT=0` disables, `AIRDROP_SPLAT_ITERS` (6000), `AIRDROP_SPLAT_MAX_SIDE` (640),
`AIRDROP_SPLAT_MAX_GAUSSIANS` (220000). Self-test: `python splat/make_synthetic.py work && python splat/train_splat.py work`.

## Project layout

```
backend/                     Python 3.10+ FastAPI
  app/main.py                POST /api/reconstruct, WS /ws/{job_id}, GET /api/jobs/{id}, /outputs, serves frontend/dist
  app/jobs.py                job queue (one GPU job at a time) + thread-safe progress fan-out
  app/device.py              CUDA → MPS → CPU detection
  app/pipelines/photo.py     Pipeline A: Depth-Anything-V2 metric depth → unproject → flying-pixel filter → floor levelling
  app/pipelines/video.py     Pipeline B: Laplacian keyframes (12–20) → DUSt3R if installed, else depth-aligned PnP fusion
  app/pipelines/demo.py      procedural park bench (instant test mode)
  app/pipelines/geometry.py  unprojection, edge mask, RANSAC floor plane, voxel fusion
  scripts/gen_certs.py       local CA + server cert (localhost + LAN IPs), cross-platform
  tests/                     end-to-end API tests (demo / photo / video)
frontend/                    Vite + TypeScript + Three.js + WebXR + MediaPipe
  src/xr.ts                  immersive-ar session: hit-test + local-floor, dom-overlay, raw camera access
  src/hand.ts                MediaPipe HandLandmarker, pinch/open classifier, XR camera-image reader
  src/airdrop.ts             state machine: preview → grabbing → grabbed → dropping → placed
  src/shaders.ts             uTransition particle shader (curl-noise sphere → floor burst → 1:1 scene)
  src/fallback.ts            preview mode for phones without ARCore / desktop testing (camera + gyro, virtual floor at y = -1.4 m)
  public/models/             hand_landmarker.task (bundled; works offline)
certs/                       generated certificates (git-ignored)
start.sh / start.ps1         one-command setup + run
```

## API

| | |
|---|---|
| `POST /api/reconstruct` | `multipart/form-data`: `mode` = `photo` \| `video` \| `demo`, `file` = image/video (not needed for demo) → `{"job_id"}` |
| `WS /ws/{job_id}` | JSON snapshots `{status, progress 0-100, message, url, result, error}` until `done`/`error` |
| `GET /api/jobs/{job_id}` | same snapshot (polling fallback) |
| `GET /outputs/<job>.ply` | binary little-endian PLY: `x y z` float + `red green blue` uchar; metres, +Y up, floor at y = 0 |
| `GET /api/health` | compute device, torch/transformers availability, depth model id |

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `AIRDROP_DEPTH_MODEL` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | any HF depth model id or local folder (e.g. `...-Metric-Outdoor-Small-hf` for outdoor photos) |
| `AIRDROP_DEVICE` | `auto` | `cuda` / `mps` / `cpu` |
| `AIRDROP_MAX_POINTS` | `250000` | cap per scene (mobile GPU budget) |
| `AIRDROP_PHOTO_MAX_SIDE` | `640` | resolution used for unprojection |
| `AIRDROP_EDGE_THRESHOLD` | `0.06` | relative depth jump treated as a discontinuity (flying pixels) |
| `AIRDROP_MAX_DEPTH` | `8.0` | drop points further than this (m) |
| `AIRDROP_ALLOW_DEPTH_FALLBACK` | `1` | `0` = fail instead of using heuristic depth when the model can't load |
| `PORT` | `8443` | server port (`start.sh`) |

Optional: install [DUSt3R](https://github.com/naver/dust3r) into `backend/.venv` and video jobs use it
automatically (scale fixed with the metric depth model); `pip install pillow-heif` for HEIC photos.

## Development

```bash
cd backend && .venv/bin/python -m pytest -q        # API tests (demo, photo, video, errors)
cd frontend && npm run typecheck && npm run build
./start.sh --dev                                    # Vite on https://localhost:5173 with API proxy to :8443
```
Desktop testing without a phone: open `https://localhost:8443/?fallback=1` (preview mode; drag to
look, WASD to move). Add `&debug` to expose `window.__airdrop`.

## Known limitations

- **Hand tracking inside WebXR depends on the phone.** ARCore owns the camera during an AR
  session. The app requests WebXR *Raw Camera Access* (`camera-access`, Chrome on ARCore devices)
  and feeds those frames to MediaPipe; where Chrome doesn't grant it, a parallel `getUserMedia`
  is tried, and if that fails too the **Hold to Grab** button is the way to interact.
- **Hand depth is assumed** (~35 cm in front of the camera); MediaPipe gives 2D image position only.
- **Photo card + throw:** photo scenes start as a floating photo card; pinch pulls it out as a particle cluster in its own colours, opening the hand throws it to the floor in front of you and the scene grows outwards from there, with you standing where the photo was taken.
- **Single-photo scenes are 2.5D:** you see the front surface of what the camera saw; walking
  behind objects shows holes. Video mode fills in more geometry.
- **Metric scale** comes from the depth model (indoor model by default). Expect roughly correct,
  not exact, life size. Pick the outdoor model for outdoor photos.
- **Video fallback (PnP fusion)** needs texture and sideways motion; with too little it falls back
  to the sharpest single frame (reported as a warning on the phone).
- **Preview mode** (no ARCore) only tracks rotation via the gyroscope, not walking.
- Without PyTorch (or offline before the first model download) photo/video use a crude
  heuristic depth and the phone shows a warning. Demo mode always works.

## AI views from one photo (experimental)

`mode=ai` (or `backend\.venv\Scripts\python backend\scripts\ai_photo.py photo.jpg`) turns a single
photo into a scene you can look around in. It is built for a 4 GB GPU: the photo's metric depth gives a
point cloud, a path of ~18 new cameras (step back, orbit, pan, up/down) renders it, Stable Diffusion 1.5
inpainting paints the holes (areas hidden behind objects or outside the frame), the painted pixels get
depth and join the cloud, and finally all views train Gaussian splats with the known poses.
Everything not visible in the original photo is invented by the AI; the photo's own pixels are kept.
A contact sheet of the AI views is saved as `data/outputs/<id>_views.jpg`.
Needs `pip install diffusers accelerate` in the backend venv (first run downloads ~2 GB of weights).
Expect roughly 30-60 minutes on a T600.
