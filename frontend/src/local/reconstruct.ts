// Photo -> coloured point cloud entirely on the phone (port of backend/app/pipelines/photo.py,
// without the layered fill). Output is ready for AirdropCloud: metres, +Y up, floor at y=0,
// original camera position at x=z=0 so the drop puts you where the photo was taken.
import * as THREE from 'three';
import { estimateDepth } from './depth';

type Progress = (pct: number, msg: string) => void;

export interface LocalResult {
  geometry: THREE.BufferGeometry;
  numPoints: number;
  pointSize: number;
  /** Height of the original camera above the floor (m); the camera is at x=z=0. */
  cameraHeight: number;
  /** Viewing direction of the original camera in the levelled scene. */
  cameraForward: [number, number, number];
  method: string;
  warnings: string[];
  seconds: number;
}

const MAX_SIDE = 512; // phone budget: ~200k points
const HFOV_DEG = 66;
const EDGE_REL = 0.06;
const MAX_DEPTH = 8;

async function loadImage(file: File): Promise<HTMLCanvasElement> {
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' } as ImageBitmapOptions);
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const c = document.createElement('canvas');
  c.width = Math.max(8, Math.round(bmp.width * s));
  c.height = Math.max(8, Math.round(bmp.height * s));
  c.getContext('2d')!.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  return c;
}

/** Remove pixels whose 3x3 neighbourhood spans a large relative depth range (flying pixels). */
function edgeMask(d: Float32Array, w: number, h: number): Uint8Array {
  const edge = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const v = d[(y + dy) * w + x + dx];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if ((hi - lo) / Math.max(d[y * w + x], 1e-6) > EDGE_REL) edge[y * w + x] = 1;
    }
  }
  // dilate by one pixel
  const ok = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      let e = 0;
      for (let dy = -1; dy <= 1 && !e; dy++) for (let dx = -1; dx <= 1; dx++) if (edge[(y + dy) * w + x + dx]) { e = 1; break; }
      ok[y * w + x] = e ? 0 : 1;
    }
  }
  return ok;
}

/** RANSAC a roughly horizontal floor plane among the lowest points; returns rotation to level it. */
function levelFloor(pos: Float32Array, n: number): THREE.Quaternion | null {
  if (n < 500) return null;
  const ys: number[] = [];
  const step = Math.max(1, Math.floor(n / 20000));
  for (let i = 0; i < n; i += step) ys.push(pos[i * 3 + 1]);
  ys.sort((a, b) => a - b);
  const cut = ys[Math.floor(ys.length * 0.3)];
  const cand: THREE.Vector3[] = [];
  for (let i = 0; i < n; i += step) if (pos[i * 3 + 1] <= cut) cand.push(new THREE.Vector3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]));
  if (cand.length < 100) return null;
  const cosMax = Math.cos(THREE.MathUtils.degToRad(35));
  let best = 0;
  let bestN: THREE.Vector3 | null = null;
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  for (let it = 0; it < 150; it++) {
    const p0 = cand[(Math.random() * cand.length) | 0];
    const p1 = cand[(Math.random() * cand.length) | 0];
    const p2 = cand[(Math.random() * cand.length) | 0];
    const nrm = a.subVectors(p1, p0).cross(b.subVectors(p2, p0));
    const len = nrm.length();
    if (len < 1e-9) continue;
    nrm.divideScalar(len);
    if (nrm.y < 0) nrm.negate();
    if (nrm.y < cosMax) continue;
    const dd = -nrm.dot(p0);
    let inl = 0;
    for (const p of cand) if (Math.abs(nrm.dot(p) + dd) < 0.03) inl++;
    if (inl > best) {
      best = inl;
      bestN = nrm.clone();
    }
  }
  if (!bestN || best < 0.15 * cand.length) return null;
  return new THREE.Quaternion().setFromUnitVectors(bestN, new THREE.Vector3(0, 1, 0));
}

export async function reconstructPhotoLocally(file: File, progress: Progress, mock = false): Promise<LocalResult> {
  const t0 = performance.now();
  progress(2, 'Reading photo');
  const canvas = await loadImage(file);
  const w = canvas.width;
  const h = canvas.height;
  const f = w / 2 / Math.tan(THREE.MathUtils.degToRad(HFOV_DEG) / 2);
  const depth = await estimateDepth(canvas, f, progress, mock);
  progress(80, 'Building 3D points');
  await new Promise((r) => setTimeout(r, 0));
  const d = depth.data;
  const rgba = canvas.getContext('2d')!.getImageData(0, 0, w, h).data;
  const ok = edgeMask(d, w, h);
  const pos = new Float32Array(w * h * 3);
  const col = new Float32Array(w * h * 3);
  const size = new Float32Array(w * h);
  let n = 0;
  const cx = w / 2;
  const cy = h / 2;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const z = d[i];
      if (!ok[i] || !(z > 0.1) || z > MAX_DEPTH) continue;
      // cv frame (x right, y down, z forward) -> three frame (y up, z towards viewer)
      pos[n * 3] = ((x - cx) / f) * z;
      pos[n * 3 + 1] = -((y - cy) / f) * z;
      pos[n * 3 + 2] = -z;
      col[n * 3] = rgba[i * 4] / 255;
      col[n * 3 + 1] = rgba[i * 4 + 1] / 255;
      col[n * 3 + 2] = rgba[i * 4 + 2] / 255;
      // Grazing surfaces (floor, side walls): size by the 3D spacing to the nearest neighbour row/column.
      const base = (1.5 * z) / f;
      const good = (j: number) => ok[j] && d[j] > 0.1 && d[j] <= MAX_DEPTH;
      const gap = (j: number, xj: number, yj: number) => {
        const zj = d[j];
        return Math.hypot(((xj - cx) / f) * zj - ((x - cx) / f) * z, ((yj - cy) / f) * zj - ((y - cy) / f) * z, zj - z);
      };
      let gx = Infinity;
      let gy = Infinity;
      if (x > 0 && good(i - 1)) gx = gap(i - 1, x - 1, y);
      if (x < w - 1 && good(i + 1)) gx = Math.min(gx, gap(i + 1, x + 1, y));
      if (y > 0 && good(i - w)) gy = gap(i - w, x, y - 1);
      if (y < h - 1 && good(i + w)) gy = Math.min(gy, gap(i + w, x, y + 1));
      const foot = Math.max(gx === Infinity ? 0 : gx, gy === Infinity ? 0 : gy);
      size[n] = Math.min(Math.max(base, 1.15 * foot), 6 * base);
      n++;
    }
  }
  if (n < 100) throw new Error('Too few valid depth pixels in this photo');
  const warnings: string[] = [];
  progress(90, 'Levelling onto the floor');
  const q = levelFloor(pos, n);
  const v = new THREE.Vector3();
  if (q) {
    for (let i = 0; i < n; i++) {
      v.fromArray(pos, i * 3).applyQuaternion(q);
      v.toArray(pos, i * 3);
    }
  } else warnings.push('No floor plane detected; scene placed by its lowest points.');
  const ys: number[] = [];
  const step = Math.max(1, Math.floor(n / 20000));
  for (let i = 0; i < n; i += step) ys.push(pos[i * 3 + 1]);
  ys.sort((a, b) => a - b);
  const floorY = ys[Math.floor(ys.length * 0.02)];
  for (let i = 0; i < n; i++) pos[i * 3 + 1] -= floorY;

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos.slice(0, n * 3), 3));
  g.setAttribute('color', new THREE.BufferAttribute(col.slice(0, n * 3), 3));
  g.setAttribute('aSize', new THREE.BufferAttribute(size.slice(0, n), 1));
  warnings.push('Made on the phone: lower resolution and no background fill. Connect the PC over Wi-Fi for full quality.');
  progress(100, 'Done');
  return {
    geometry: g,
    numPoints: n,
    pointSize: 0.01,
    cameraHeight: -floorY,
    cameraForward: (q ? new THREE.Vector3(0, 0, -1).applyQuaternion(q) : new THREE.Vector3(0, 0, -1)).toArray() as [number, number, number],
    method: `photo: ${depth.model}`,
    warnings,
    seconds: Math.round((performance.now() - t0) / 100) / 10,
  };
}
