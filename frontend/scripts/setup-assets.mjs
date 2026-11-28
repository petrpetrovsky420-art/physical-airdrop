// Copies the MediaPipe WASM runtime into public/ and fetches the hand-landmark model, so the
// phone loads everything from the local PC (works offline / without CDN access).
import { copyFileSync, existsSync, mkdirSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const wasmSrc = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const wasmDst = join(root, 'public', 'mediapipe', 'wasm');
const modelDst = join(root, 'public', 'models', 'hand_landmarker.task');
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

if (existsSync(wasmSrc)) {
  mkdirSync(wasmDst, { recursive: true });
  for (const f of readdirSync(wasmSrc)) copyFileSync(join(wasmSrc, f), join(wasmDst, f));
  console.log('[assets] MediaPipe wasm copied to public/mediapipe/wasm');
} else {
  console.warn('[assets] @mediapipe/tasks-vision not installed yet; skipping wasm copy');
}

if (existsSync(modelDst) && statSync(modelDst).size > 1_000_000) {
  console.log('[assets] hand_landmarker.task present');
} else {
  mkdirSync(dirname(modelDst), { recursive: true });
  try {
    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    writeFileSync(modelDst, Buffer.from(await res.arrayBuffer()));
    console.log('[assets] downloaded hand_landmarker.task');
  } catch (err) {
    console.warn(`[assets] could not download hand model (${err}). Hand tracking will be disabled; ` +
      `the Hold-to-Grab button still works. Download it manually to public/models/hand_landmarker.task`);
  }
}
