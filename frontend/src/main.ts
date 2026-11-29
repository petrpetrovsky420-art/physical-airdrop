import * as THREE from 'three';
import './style.css';
import { AirdropExperience, type AirdropState } from './airdrop';
import { api, getServer, health, setServer, submitJob, watchJob, type JobResult, type JobSnapshot, type Mode } from './api';
import { buildBenchGeometry } from './local/demo';
import { reconstructPhotoLocally } from './local/reconstruct';
import type { ARBackend } from './backend-types';
import { SparkRenderer } from '@sparkjsdev/spark';
import { AirdropCloud } from './cloud';
import { FallbackBackend } from './fallback';
import { XRBackend } from './xr';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const panels = { home: $('home'), progress: $('progress'), ready: $('ready'), hud: $('hud') };
type Panel = keyof typeof panels;

function show(panel: Panel): void {
  for (const [k, el] of Object.entries(panels)) el.classList.toggle('hidden', k !== panel);
}

let toastTimer: number | undefined;
function toast(msg: string, ms = 3500): void {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el.classList.add('hidden'), ms);
}

// ---- renderer --------------------------------------------------------------------------------
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 0);
renderer.xr.enabled = true;
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const xrUserCamera = new THREE.PerspectiveCamera(70, window.innerWidth / window.innerHeight, 0.01, 100);
scene.add(xrUserCamera);
// Gaussian-splat renderer (sorts and draws every SplatMesh in the scene).
const spark = new SparkRenderer({ renderer });
scene.add(spark);

// ---- state -----------------------------------------------------------------------------------
const params = new URLSearchParams(location.search);
const forceFallback = params.has('fallback');
let cloud: AirdropCloud | null = null;
let currentJob: ReturnType<typeof watchJob> | null = null;
let experience: AirdropExperience | null = null;
let backend: ARBackend | null = null;
let xrSupported = false;
let serverOk = false;
const LAST_JOB_KEY = 'airdrop.lastJob';
const RESUME_KEY = 'airdrop.resume';

async function checkServer(): Promise<void> {
  $('server-status').textContent = 'Looking for the PC…';
  try {
    const h = await health();
    const gpu = h.device.device === 'cpu' ? 'CPU' : h.device.device.toUpperCase();
    const depth = h.device.torch_available && h.device.transformers_available ? 'neural depth' : 'heuristic depth (no torch)';
    serverOk = true;
    $('server-status').textContent = `Connected to PC · ${gpu} · ${depth}`;
  } catch {
    serverOk = false;
    $('server-status').textContent = 'No PC connected: photos are turned into 3D on the phone. Video needs the PC.';
  }
}

void (async () => {
  $<HTMLInputElement>('server-input').value = getServer();
  await checkServer();
  xrSupported = !forceFallback && (await XRBackend.isSupported());
  const hasScene = serverOk && !!(await latestScene());
  $('reopen-btn').classList.toggle('hidden', !hasScene);
  let resume = false;
  try {
    resume = sessionStorage.getItem(RESUME_KEY) === '1';
    sessionStorage.removeItem(RESUME_KEY);
  } catch { /* ignore */ }
  if (resume && hasScene) await reopenLast();
})();
$('server-save').addEventListener('click', () => {
  setServer($<HTMLInputElement>('server-input').value);
  void checkServer();
});

// ---- capture / upload ------------------------------------------------------------------------
function showReady(info: string, warnings: string[]): void {
  $('ready-info').textContent = info;
  $('ready-warnings').innerHTML = '';
  for (const w of warnings) {
    const li = document.createElement('li');
    li.textContent = w;
    $('ready-warnings').appendChild(li);
  }
  $('ar-support').textContent = xrSupported
    ? 'Native WebXR AR with floor detection.'
    : 'WebXR AR is not available here (needs Chrome on an ARCore phone with "Google Play Services for AR"). ' +
      'Starting preview mode instead: camera + gyroscope with a virtual floor 1.4 m below the phone.';
  show('ready');
}

/** No PC: demo is generated and photos are reconstructed in the browser. */
async function runLocal(mode: Mode, file: File | null): Promise<void> {
  show('progress');
  $('progress-title').textContent = mode === 'demo' ? 'Generating demo scene…' : 'Turning the photo into 3D on the phone…';
  setProgress(0, '');
  try {
    cloud?.dispose();
    cloud = null;
    if (mode === 'demo') {
      const t0 = performance.now();
      cloud = new AirdropCloud(buildBenchGeometry(), 0.012);
      cloud.anchor = 'center';
      await prepareSplats(cloud);
      const n = cloud.points.geometry.getAttribute('position').count;
      showReady(`${n.toLocaleString()} points · demo: park bench · ${((performance.now() - t0) / 1000).toFixed(1)}s on phone`, []);
      return;
    }
    const r = await reconstructPhotoLocally(file!, setProgress, params.has('mockdepth'));
    cloud = new AirdropCloud(r.geometry, r.pointSize);
    cloud.anchor = 'camera';
    cloud.cameraHeight = r.cameraHeight;
    cloud.cameraForward.fromArray(r.cameraForward);
    await prepareSplats(cloud);
    showReady(`${r.numPoints.toLocaleString()} points · ${r.method} · ${r.seconds}s on phone`, r.warnings);
  } catch (err) {
    console.error(err);
    toast((err as Error).message, 7000);
    show('home');
  }
}

/**
 * Turn the loaded scene into Gaussian splats (or load the PC's trained splats). Failures fall back to particles only.
 * The placed scene stays as particles by default (preferred look, and lighter on the phone GPU); `?splat` turns splats on.
 */
async function prepareSplats(c: AirdropCloud, splatUrl?: string): Promise<void> {
  if (!params.has('splat') || params.has('nosplat')) return;
  setProgress(100, 'Building Gaussian splats');
  try {
    if (splatUrl) await c.loadSplatUrl(splatUrl);
    else await c.buildSplats();
  } catch (err) {
    console.warn('[splat] failed, using particles only', err);
  }
}

function lastJob(): { url: string; result: JobResult } | null {
  try {
    return JSON.parse(localStorage.getItem(LAST_JOB_KEY) ?? 'null');
  } catch {
    return null;
  }
}

/** Download a finished PC scene (points + optional trained splats) and show it as ready. */
async function loadPcResult(url: string, r: JobResult): Promise<void> {
  show('progress');
  $('progress-title').textContent = 'Downloading point cloud…';
  cloud?.dispose();
  cloud = null;
  const c = await AirdropCloud.load(api(url), r.point_size, (f) => setProgress(f * 100, 'Downloading .ply'));
  c.anchor = r.anchor === 'camera' ? 'camera' : 'center';
  c.cameraHeight = typeof r.camera_height === 'number' ? r.camera_height : null;
  if (Array.isArray(r.camera_forward)) c.cameraForward.fromArray(r.camera_forward as number[]);
  await prepareSplats(c, typeof r.splat_url === 'string' ? api(r.splat_url) : undefined);
  cloud = c;
  showReady(`${r.num_points.toLocaleString()} points · ${r.method} · ${r.seconds}s on PC`, r.warnings);
}

/** Newest finished scene on the PC (survives PC restarts), else the one remembered on this phone. */
async function latestScene(): Promise<{ url: string; result: JobResult } | null> {
  try {
    const r = await fetch(api('/api/scenes?limit=1'), { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      const list = await r.json();
      if (Array.isArray(list) && list.length) return list[0];
    }
  } catch { /* older PC version or offline */ }
  return lastJob();
}

async function reopenLast(): Promise<void> {
  const last = await latestScene();
  if (!last) return;
  try {
    await loadPcResult(last.url, last.result);
  } catch (err) {
    toast(`Could not reopen the last scene: ${(err as Error).message}`, 6000);
    show('home');
  }
}

// The phone can drop the WebGL context when it runs out of graphics memory (or the app was in the
// background). Reload cleanly and reopen the last PC scene, so nothing has to be recorded again.
renderer.domElement.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  toast('Graphics memory ran out: reloading and reopening the scene…', 4000);
  try {
    sessionStorage.setItem(RESUME_KEY, '1');
  } catch { /* ignore */ }
  void XRBackend.endActive();
  setTimeout(() => location.reload(), 800);
});

async function runJob(mode: Mode, file: File | null): Promise<void> {
  if (!serverOk) {
    if (mode === 'video') {
      toast('Video needs the PC. Connect it over Wi-Fi (settings below) or use a photo.', 6000);
      return;
    }
    return runLocal(mode, file);
  }
  show('progress');
  $('progress-title').textContent = mode === 'demo' ? 'Generating demo scene…' : 'Uploading to PC…';
  setProgress(0, '');
  try {
    const jobId = await submitJob(mode, file, (f) => setProgress(f * 100, `Uploading ${(f * 100).toFixed(0)}%`));
    $('progress-title').textContent = mode === 'demo' ? 'Generating demo scene…' : 'Reconstructing 3D scene on PC…';
    setProgress(0, 'Queued');
    const job = watchJob(jobId, (s: JobSnapshot) => setProgress(s.progress, s.message));
    currentJob = job;
    const done = await job.promise;
    if (currentJob !== job) return; // user pressed Back
    currentJob = null;
    await loadPcResult(done.url!, done.result!);
    try {
      localStorage.setItem(LAST_JOB_KEY, JSON.stringify({ url: done.url, result: done.result }));
    } catch { /* storage unavailable */ }
  } catch (err) {
    currentJob = null;
    toast((err as Error).message, 6000);
    show('home');
  }
}

function setProgress(pct: number, msg: string): void {
  $('progress-fill').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  $('progress-msg').textContent = msg;
}

function onFile(input: HTMLInputElement, mode: Mode): void {
  input.addEventListener('change', () => {
    const file = input.files?.[0];
    input.value = '';
    if (file) void runJob(mode, file);
  });
}
onFile($<HTMLInputElement>('photo-input'), 'photo');
onFile($<HTMLInputElement>('video-input'), 'video');
$('demo-btn').addEventListener('click', () => void runJob('demo', null));
$('reopen-btn').addEventListener('click', () => void reopenLast());
$('cancel-btn').addEventListener('click', () => {
  currentJob?.cancel();
  currentJob = null;
  show('home');
});
$('back-btn').addEventListener('click', () => {
  void XRBackend.endActive();
  show('home');
});
// Leaving the page (Android back / app switch) must not keep an immersive session alive.
window.addEventListener('pagehide', () => void XRBackend.endActive());

// ---- AR --------------------------------------------------------------------------------------
const hudCallbacks = {
  status(state: AirdropState, hint: string) {
    const labels: Record<AirdropState, string> = {
      preview: 'Preview', grabbing: 'Pulling out', grabbed: 'Holding', ungrabbing: 'Preview',
      throwing: 'Throwing', dropping: 'Dropping', placed: 'Placed',
    };
    $('hud-status').textContent = labels[state];
    $('hint').textContent = hint;
  },
  placed(isPlaced: boolean) {
    $('grab-btn').textContent = isPlaced ? '↺ Pick up' : '✨ Drop into the room';
  },
};

async function startAR(): Promise<void> {
  if (!cloud) return;
  const btn = $<HTMLButtonElement>('start-ar-btn');
  btn.disabled = true;
  try {
    if (xrSupported) {
      backend = await XRBackend.start(renderer, $('overlay'), endAR);
    } else {
      backend = await FallbackBackend.start($<HTMLVideoElement>('camera'), renderer, stage);
    }
    document.body.classList.add('in-ar');
    show('hud');
    experience = new AirdropExperience(scene, cloud, backend, hudCallbacks);
    if (params.has('debug')) Object.assign(window, { __airdrop: { experience, scene, renderer, THREE } });
    // In WebXR, render with an ordinary scene camera: three.js replaces its pose/projection with the
    // XR viewer's every frame (standard pattern; near plane small enough for a hand-held miniature).
    const renderCam = backend.kind === 'fallback' ? (backend as FallbackBackend).camera : xrUserCamera;
    const debugEl = params.has('debug') ? $('debug') : null;
    if (debugEl) debugEl.classList.remove('hidden');
    let frameNo = 0;
    renderer.setAnimationLoop((_t, frame) => {
      if (!experience) return;
      experience.tick(frame);
      renderer.render(scene, renderCam);
      if (debugEl && frameNo++ % 20 === 0) debugEl.textContent = experience.debugInfo(renderer);
    });
    if (backend.kind === 'fallback') {
      window.setTimeout(() => {
        if (backend?.kind === 'fallback' && !(backend as FallbackBackend).gyroActive) {
          toast('No gyroscope data: drag to look around, WASD to move (desktop).', 5000);
        }
      }, 1500);
    }
  } catch (err) {
    console.error(err);
    toast(`Could not start AR: ${(err as Error).message}`, 7000);
    backend?.end();
    backend = null;
  } finally {
    btn.disabled = false;
  }
}

function endAR(): void {
  renderer.setAnimationLoop(null);
  experience?.dispose();
  experience = null;
  if (backend?.kind === 'fallback') backend.end();
  backend = null;
  document.body.classList.remove('in-ar');
  renderer.clear();
  show('ready');
}

$('start-ar-btn').addEventListener('click', () => void startAR());
$('exit-btn').addEventListener('click', () => {
  if (backend?.kind === 'webxr') backend.end(); // fires 'end' -> endAR
  else endAR();
});
// Main button: Drop the preview into the room / Pick the placed scene up again.
$('grab-btn').addEventListener('click', () => experience?.primaryAction());

// Touch gestures on the AR view: one finger turns the model, two fingers pinch to resize,
// double tap resets.
const touchEl = $('touch');
const pointers = new Map<number, { x: number; y: number }>();
let pinchDist = 0;
let lastTap = 0;
touchEl.addEventListener('pointerdown', (e) => {
  touchEl.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
  }
  const now = performance.now();
  if (pointers.size === 1 && now - lastTap < 300) experience?.resetView();
  lastTap = now;
});
touchEl.addEventListener('pointermove', (e) => {
  const prev = pointers.get(e.pointerId);
  if (!prev) return;
  const cur = { x: e.clientX, y: e.clientY };
  pointers.set(e.pointerId, cur);
  if (pointers.size === 1) {
    experience?.rotateBy(((cur.x - prev.x) / window.innerWidth) * Math.PI * 1.5);
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinchDist > 10 && d > 10) experience?.scaleBy(d / pinchDist);
    pinchDist = d;
  }
});
const lift = (e: PointerEvent) => {
  pointers.delete(e.pointerId);
  pinchDist = 0;
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
  }
};
touchEl.addEventListener('pointerup', lift);
touchEl.addEventListener('pointercancel', lift);
touchEl.addEventListener('beforexrselect', (e) => e.preventDefault());

// Taps on DOM-overlay UI must not also fire WebXR 'select' events.
for (const el of document.querySelectorAll('#hud button')) {
  el.addEventListener('beforexrselect', (e) => e.preventDefault());
}

window.addEventListener('resize', () => {
  if (!renderer.xr.isPresenting) renderer.setSize(window.innerWidth, window.innerHeight);
});

show('home');

// Installable app (PWA): offline shell; only on secure origins.
if ('serviceWorker' in navigator && window.isSecureContext && !params.has('nosw')) {
  navigator.serviceWorker.register('./sw.js').catch((err) => console.warn('[sw]', err));
}
