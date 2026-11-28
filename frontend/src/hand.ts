import { FilesetResolver, HandLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision';

export const PINCH_THRESHOLD = 0.05; // normalized 3D distance thumb tip (4) <-> index tip (8)
export const RELEASE_THRESHOLD = 0.12; // open hand

export interface HandSample {
  /** Normalized image coords (0..1, origin top-left) of the pinch point (midpoint of landmarks 4 and 8). */
  x: number;
  y: number;
  /** Normalized 3D distance between thumb tip and index tip. */
  spread: number;
  landmarks: NormalizedLandmark[];
}

/** MediaPipe HandLandmarker wrapper. Assets are served locally from /mediapipe and /models. */
export class HandTracker {
  private lastTs = 0;

  private constructor(private readonly landmarker: HandLandmarker) {}

  static async create(): Promise<HandTracker> {
    const base = import.meta.env.BASE_URL;
    const fileset = await FilesetResolver.forVisionTasks(`${base}mediapipe/wasm`);
    const make = (delegate: 'GPU' | 'CPU') =>
      HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: `${base}models/hand_landmarker.task`, delegate },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    try {
      return new HandTracker(await make('GPU'));
    } catch (err) {
      console.warn('[hand] GPU delegate failed, using CPU', err);
      return new HandTracker(await make('CPU'));
    }
  }

  detect(source: TexImageSource): HandSample | null {
    // detectForVideo requires strictly increasing timestamps.
    const ts = Math.max(performance.now(), this.lastTs + 1);
    this.lastTs = ts;
    const result = this.landmarker.detectForVideo(source, ts);
    const lm = result.landmarks?.[0];
    if (!lm || lm.length < 9) return null;
    const a = lm[4];
    const b = lm[8];
    const spread = Math.hypot(a.x - b.x, a.y - b.y, (a.z ?? 0) - (b.z ?? 0));
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, spread, landmarks: lm };
  }

  close(): void {
    this.landmarker.close();
  }
}

/** WebXR Raw Camera Access types (not yet in @types/webxr). */
interface XRCamera {
  readonly width: number;
  readonly height: number;
}

export type PinchState = 'open' | 'pinched' | 'neutral';

/** Debounced classification of the 4-8 distance into pinched / open / in-between. */
export class PinchClassifier {
  state: PinchState = 'neutral';
  private candidate: PinchState = 'neutral';
  private count = 0;

  constructor(private readonly frames = 2) {}

  update(spread: number | null): PinchState {
    let raw: PinchState;
    if (spread === null) raw = 'neutral';
    else if (spread < PINCH_THRESHOLD) raw = 'pinched';
    else if (spread > RELEASE_THRESHOLD) raw = 'open';
    else raw = this.state === 'pinched' ? 'pinched' : 'neutral'; // hysteresis: stay pinched in between
    if (raw === this.candidate) this.count++;
    else {
      this.candidate = raw;
      this.count = 1;
    }
    if (this.count >= this.frames) this.state = this.candidate;
    return this.state;
  }
}

/**
 * Reads the AR camera image during a WebXR frame (WebXR Raw Camera Access, feature "camera-access")
 * and downsamples it to a small ImageData that MediaPipe can consume. Requires WebGL2.
 */
export class XRCameraReader {
  private readonly binding: XRWebGLBinding;
  private srcFbo: WebGLFramebuffer | null = null;
  private dstFbo: WebGLFramebuffer | null = null;
  private dstRb: WebGLRenderbuffer | null = null;
  private pixels: Uint8Array | null = null;
  private image: ImageData | null = null;
  private w = 0;
  private h = 0;

  constructor(session: XRSession, private readonly gl: WebGL2RenderingContext, private readonly maxSide = 320) {
    this.binding = new XRWebGLBinding(session, gl);
  }

  /** Returns the current camera frame (top-left origin) or null if raw camera access is unavailable. */
  read(view: XRView): ImageData | null {
    const cam = (view as XRView & { camera?: XRCamera }).camera;
    if (!cam) return null;
    const gl = this.gl;
    const tex = (this.binding as XRWebGLBinding & { getCameraImage(c: XRCamera): WebGLTexture | null }).getCameraImage(cam);
    if (!tex) return null;
    const scale = Math.min(1, this.maxSide / Math.max(cam.width, cam.height));
    const w = Math.max(1, Math.round(cam.width * scale));
    const h = Math.max(1, Math.round(cam.height * scale));
    if (w !== this.w || h !== this.h || !this.dstFbo) this.allocate(w, h);

    const prevRead = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
    const prevDraw = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.srcFbo);
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.dstFbo);
    gl.blitFramebuffer(0, 0, cam.width, cam.height, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.dstFbo);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, this.pixels!);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, prevRead);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, prevDraw);

    // GL rows are bottom-up; flip into the ImageData.
    const src = this.pixels!;
    const dst = this.image!.data;
    const row = w * 4;
    for (let y = 0; y < h; y++) dst.set(src.subarray((h - 1 - y) * row, (h - y) * row), y * row);
    return this.image;
  }

  private allocate(w: number, h: number): void {
    const gl = this.gl;
    this.dispose();
    this.w = w;
    this.h = h;
    this.srcFbo = gl.createFramebuffer();
    this.dstFbo = gl.createFramebuffer();
    this.dstRb = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.dstRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, w, h);
    const prev = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.dstFbo);
    gl.framebufferRenderbuffer(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, this.dstRb);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, prev);
    this.pixels = new Uint8Array(w * h * 4);
    this.image = new ImageData(w, h);
  }

  dispose(): void {
    const gl = this.gl;
    if (this.srcFbo) gl.deleteFramebuffer(this.srcFbo);
    if (this.dstFbo) gl.deleteFramebuffer(this.dstFbo);
    if (this.dstRb) gl.deleteRenderbuffer(this.dstRb);
    this.srcFbo = this.dstFbo = null;
    this.dstRb = null;
  }
}
