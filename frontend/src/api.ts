export type Mode = 'photo' | 'video' | 'demo';

export interface JobResult {
  num_points: number;
  point_size: number;
  method: string;
  warnings: string[];
  seconds: number;
  [k: string]: unknown;
}

export interface JobSnapshot {
  job_id: string;
  status: 'queued' | 'running' | 'done' | 'error';
  progress: number;
  message: string;
  url: string | null;
  result: JobResult | null;
  error: string | null;
}

export interface Health {
  ok: boolean;
  device: { device: string; name: string; torch_available: boolean; transformers_available: boolean };
  depth_model: string;
}

const SERVER_KEY = 'airdrop.server';

/** PC server base URL ('' = same origin, i.e. the page is served by the PC itself). */
export function getServer(): string {
  try {
    return localStorage.getItem(SERVER_KEY) ?? '';
  } catch {
    return '';
  }
}

export function setServer(url: string): void {
  try {
    if (url) localStorage.setItem(SERVER_KEY, url.trim().replace(/\/+$/, ''));
    else localStorage.removeItem(SERVER_KEY);
  } catch {
    /* storage unavailable: setting lasts for this page only */
  }
}

/** Absolute URL of a server path (API, WebSocket or /outputs file). */
export const api = (path: string) => {
  const base = getServer();
  const root = base ? `${base}/` : new URL('./', location.href).toString();
  return new URL(path.replace(/^\//, ''), root).toString();
};

export async function health(): Promise<Health> {
  const r = await fetch(api('/api/health'), { signal: AbortSignal.timeout(4000) });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

/** Upload with progress (XHR, since fetch has no upload progress). Resolves with the job id. */
export function submitJob(mode: Mode, file: File | null, onUpload: (fraction: number) => void): Promise<string> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('mode', mode);
    if (file) form.append('file', file, file.name || (mode === 'video' ? 'capture.mp4' : 'capture.jpg'));
    const xhr = new XMLHttpRequest();
    xhr.open('POST', api('/api/reconstruct'));
    xhr.upload.onprogress = (e) => e.lengthComputable && onUpload(e.loaded / e.total);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText).job_id);
      else {
        let detail = xhr.statusText;
        try { detail = JSON.parse(xhr.responseText).detail ?? detail; } catch { /* not JSON */ }
        reject(new Error(`Upload failed (${xhr.status}): ${detail}`));
      }
    };
    xhr.onerror = () => reject(new Error('Network error: is the PC server reachable?'));
    xhr.send(form);
  });
}

/** Follow a job over WebSocket, falling back to HTTP polling if the socket fails (e.g. a certificate or proxy issue). */
export function watchJob(jobId: string, onUpdate: (s: JobSnapshot) => void): { promise: Promise<JobSnapshot>; cancel: () => void } {
  let cancelled = false;
  let ws: WebSocket | null = null;
  let timer: number | undefined;
  const promise = new Promise<JobSnapshot>((resolve, reject) => {
    let finished = false;
    let polling = false;
    const finish = (s: JobSnapshot) => {
      finished = true;
      if (s.status === 'done') resolve(s);
      else reject(new Error(s.error ?? 'Reconstruction failed'));
    };
    const poll = async () => {
      if (cancelled) return;
      try {
        const r = await fetch(api(`/api/jobs/${jobId}`));
        const s: JobSnapshot = await r.json();
        onUpdate(s);
        if (s.status === 'done' || s.status === 'error') return finish(s);
      } catch (err) {
        console.warn('[job] poll failed', err);
      }
      timer = window.setTimeout(poll, 700);
    };
    const startPoll = () => {
      if (polling || finished || cancelled) return;
      polling = true;
      void poll();
    };
    try {
      const url = new URL(api(`/ws/${jobId}`));
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
      ws = new WebSocket(url);
      ws.onmessage = (ev) => {
        const s: JobSnapshot = JSON.parse(ev.data);
        onUpdate(s);
        if (s.status === 'done' || s.status === 'error') {
          ws?.close();
          finish(s);
        }
      };
      ws.onerror = startPoll;
      ws.onclose = startPoll; // no-op once the job finished
    } catch {
      startPoll();
    }
  });
  return {
    promise,
    cancel: () => {
      cancelled = true;
      ws?.close();
      window.clearTimeout(timer);
    },
  };
}
