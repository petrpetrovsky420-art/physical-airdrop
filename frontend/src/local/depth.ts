// Monocular depth in the browser (no PC): Depth Anything V2 Small through transformers.js,
// on WebGPU when the phone has it, otherwise WebAssembly. Weights (~25-100 MB) download from
// HuggingFace on first use and are cached by the browser afterwards (works offline later).

export interface DepthMap {
  width: number;
  height: number;
  /** Metric-ish depth in metres, row-major. */
  data: Float32Array;
  model: string;
}

type Progress = (pct: number, msg: string) => void;
type Estimator = (canvas: HTMLCanvasElement) => Promise<{ data: Float32Array; width: number; height: number }>;

// Metric (indoor) model first: true metres, so 1:1 scale is right. Relative model as fallback.
const MODELS: { id: string; metric: boolean }[] = [
  { id: 'onnx-community/depth-anything-v2-small', metric: false },
];

let loaded: { estimate: Estimator; id: string; metric: boolean; device: string } | null = null;

async function load(progress: Progress) {
  if (loaded) return loaded;
  const { pipeline, env } = await import('@huggingface/transformers');
  env.allowLocalModels = false;
  const hasWebGPU = 'gpu' in navigator && !!(await (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } })
    .gpu?.requestAdapter().catch(() => null));
  const device = hasWebGPU ? 'webgpu' : 'wasm';
  let lastErr: unknown = null;
  for (const m of MODELS) {
    try {
      const files = new Map<string, number>();
      const pipe = await pipeline('depth-estimation', m.id, {
        device,
        dtype: hasWebGPU ? 'fp16' : 'q8',
        progress_callback: (p: { status: string; file?: string; progress?: number }) => {
          if (p.status === 'progress' && p.file) {
            files.set(p.file, p.progress ?? 0);
            const avg = [...files.values()].reduce((a, b) => a + b, 0) / files.size;
            progress(5 + avg * 0.4, `Downloading depth model (first time only) ${avg.toFixed(0)}%`);
          }
        },
      });
      const estimate: Estimator = async (canvas) => {
        const out = (await pipe(canvas)) as unknown as { predicted_depth: { dims: number[]; data: Float32Array } };
        const dims = out.predicted_depth.dims;
        return { data: out.predicted_depth.data, height: dims[dims.length - 2], width: dims[dims.length - 1] };
      };
      loaded = { estimate, id: m.id, metric: m.metric, device };
      return loaded;
    } catch (err) {
      console.warn(`[local depth] ${m.id} failed`, err);
      lastErr = err;
    }
  }
  throw new Error(`Depth model could not be loaded (${(lastErr as Error)?.message ?? lastErr}). The first run needs internet.`);
}

function bilinearResize(src: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  if (sw === dw && sh === dh) return src;
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const fy = Math.min(sh - 1, ((y + 0.5) * sh) / dh - 0.5);
    const y0 = Math.max(0, Math.floor(fy));
    const y1 = Math.min(sh - 1, y0 + 1);
    const ty = Math.max(0, fy - y0);
    for (let x = 0; x < dw; x++) {
      const fx = Math.min(sw - 1, ((x + 0.5) * sw) / dw - 0.5);
      const x0 = Math.max(0, Math.floor(fx));
      const x1 = Math.min(sw - 1, x0 + 1);
      const tx = Math.max(0, fx - x0);
      const a = src[y0 * sw + x0] * (1 - tx) + src[y0 * sw + x1] * tx;
      const b = src[y1 * sw + x0] * (1 - tx) + src[y1 * sw + x1] * tx;
      out[y * dw + x] = a * (1 - ty) + b * ty;
    }
  }
  return out;
}

function percentile(data: Float32Array, p: number): number {
  const step = Math.max(1, Math.floor(data.length / 20000));
  const s: number[] = [];
  for (let i = 0; i < data.length; i += step) if (Number.isFinite(data[i])) s.push(data[i]);
  s.sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor((p / 100) * s.length)))];
}

/** Heuristic ground-plane depth, used only for automated tests (?mockdepth) without model access. */
export function mockDepth(w: number, h: number, focal: number): Float32Array {
  const d = new Float32Array(w * h);
  const hor = 0.42 * h;
  for (let y = 0; y < h; y++) {
    const below = y - hor;
    const z = below > 1 ? Math.min(5, (1.4 * focal) / below) : 5;
    for (let x = 0; x < w; x++) {
      const bump = Math.exp(-(((x - w / 2) / (0.2 * w)) ** 2 + ((y - 0.6 * h) / (0.2 * h)) ** 2));
      d[y * w + x] = bump > 0.5 ? Math.min(z, 1.8) : z;
    }
  }
  return d;
}

export async function estimateDepth(canvas: HTMLCanvasElement, focal: number, progress: Progress, mock = false): Promise<DepthMap> {
  const w = canvas.width;
  const h = canvas.height;
  if (mock) return { width: w, height: h, data: mockDepth(w, h, focal), model: 'mock ground-plane depth (test)' };
  progress(5, 'Loading depth model');
  const m = await load(progress);
  progress(50, `Estimating depth on the phone (${m.device})`);
  const raw = await m.estimate(canvas);
  let d = bilinearResize(raw.data, raw.width, raw.height, w, h);
  if (!m.metric) {
    // Relative models output affine-invariant disparity: map to depth with a median of ~2.5 m.
    // Offset by 5 % of the disparity range so the farthest pixels don't blow up to infinity.
    const lo = percentile(d, 1);
    const eps = Math.max(0.05 * (percentile(d, 99) - lo), 1e-3);
    const depth = new Float32Array(d.length);
    for (let i = 0; i < d.length; i++) depth[i] = 1 / Math.max(d[i] - lo + eps, eps);
    const med = percentile(depth, 50);
    const k = 2.5 / med;
    for (let i = 0; i < depth.length; i++) depth[i] = Math.min(15, depth[i] * k);
    d = depth;
  }
  return { width: w, height: h, data: d, model: `${m.id.split('/')[1]} (${m.metric ? 'metric' : 'relative'}, ${m.device}, on phone)` };
}
