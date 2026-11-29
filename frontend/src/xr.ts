import * as THREE from 'three';
import type { ARBackend } from './backend-types';
import { XRCameraReader } from './hand';

const UP = new THREE.Vector3(0, 1, 0);

/** Native WebXR immersive-ar (Android Chrome / ARCore): hit-test floor + local-floor space. */
export class XRBackend implements ARBackend {
  readonly kind = 'webxr' as const;
  floorHit: THREE.Vector3 | null = null;
  handSourceInfo = 'starting';

  private readonly hitMatrix = new THREE.Matrix4();
  private readonly hitPos = new THREE.Vector3();
  private readonly hitNormal = new THREE.Vector3();
  private cameraReader: XRCameraReader | null = null;
  private rawCameraFrames = 0;
  private framesSeen = 0;
  private video: HTMLVideoElement | null = null;
  private triedUserMedia = false;
  /** Hand occlusion: WebXR depth sensing (CPU), converted to metres in a small float texture. */
  depth: { texture: THREE.DataTexture; uvMatrix: THREE.Matrix4; width: number; height: number; valid: boolean } | null = null;
  private depthBuf: Float32Array | null = null;
  /** Debug: depth at the depth-map centre and the nearest valid depth (m), plus map size/format. */
  depthStats = '';

  private constructor(
    private readonly renderer: THREE.WebGLRenderer,
    readonly session: XRSession,
    private readonly hitTestSource: XRHitTestSource,
  ) {
    const gl = renderer.getContext();
    if (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext &&
        typeof XRWebGLBinding !== 'undefined') {
      try {
        this.cameraReader = new XRCameraReader(session, gl);
      } catch (err) {
        console.warn('[xr] raw camera access unavailable', err);
      }
    }
  }

  static async isSupported(): Promise<boolean> {
    try {
      return !!navigator.xr && (await navigator.xr.isSessionSupported('immersive-ar'));
    } catch {
      return false;
    }
  }

  /** The immersive session this page currently holds (only one may exist at a time). */
  static active: XRSession | null = null;

  /** End a leftover session (e.g. from a start that failed half-way) before requesting a new one. */
  static async endActive(): Promise<void> {
    const s = XRBackend.active;
    XRBackend.active = null;
    if (s) await s.end().catch(() => undefined);
  }

  static async start(renderer: THREE.WebGLRenderer, overlayRoot: HTMLElement, onEnd: () => void): Promise<XRBackend> {
    await XRBackend.endActive();
    const session = await navigator.xr!.requestSession('immersive-ar', {
      requiredFeatures: ['hit-test', 'local-floor'],
      optionalFeatures: ['dom-overlay', 'depth-sensing'],
      domOverlay: { root: overlayRoot },
      // Only used to let the real hand show through the scene (no controls).
      depthSensing: { usagePreference: ['cpu-optimized'], dataFormatPreference: ['luminance-alpha', 'float32'] },
    } as XRSessionInit);
    XRBackend.active = session;
    let backend: XRBackend | null = null;
    session.addEventListener('end', () => {
      if (XRBackend.active === session) XRBackend.active = null;
      backend?.cleanup();
      onEnd();
    });
    try {
      renderer.xr.setReferenceSpaceType('local-floor');
      await renderer.xr.setSession(session);
      const viewerSpace = await session.requestReferenceSpace('viewer');
      const hitTestSource = await session.requestHitTestSource!({ space: viewerSpace });
      if (!hitTestSource) throw new Error('Hit-test source unavailable');
      backend = new XRBackend(renderer, session, hitTestSource);
      return backend;
    } catch (err) {
      // Never leave a half-started immersive session behind: it blocks every later Start AR.
      await XRBackend.endActive();
      throw err;
    }
  }

  update(frame?: XRFrame): void {
    this.framesSeen++;
    this.floorHit = null;
    const ref = this.renderer.xr.getReferenceSpace();
    if (!frame || !ref) return;
    this.updateDepth(frame, ref);
    const hit = frame.getHitTestResults(this.hitTestSource)[0];
    const pose = hit?.getPose(ref);
    if (!pose) return;
    this.hitMatrix.fromArray(pose.transform.matrix);
    // Hit-test pose's +Y axis is the surface normal: only accept roughly horizontal surfaces.
    this.hitNormal.setFromMatrixColumn(this.hitMatrix, 1).normalize();
    if (this.hitNormal.dot(UP) < 0.85) return;
    this.floorHit = this.hitPos.setFromMatrixPosition(this.hitMatrix);
  }

  private updateDepth(frame: XRFrame, ref: XRReferenceSpace): void {
    const sess = this.session as XRSession & { depthUsage?: string; depthDataFormat?: string };
    if (sess.depthUsage !== 'cpu-optimized') return;
    const view = frame.getViewerPose(ref)?.views[0];
    if (!view) return;
    let info: { width: number; height: number; data: ArrayBuffer; rawValueToMeters: number;
      normDepthBufferFromNormView: XRRigidTransform } | null | undefined;
    try {
      info = (frame as XRFrame & { getDepthInformation(v: XRView): typeof info }).getDepthInformation(view);
    } catch {
      return;
    }
    if (!info) {
      if (this.depth) this.depth.valid = false;
      return;
    }
    const { width: w, height: h } = info;
    if (!this.depth || this.depth.texture.image.width !== w || this.depth.texture.image.height !== h) {
      this.depth?.texture.dispose();
      this.depthBuf = new Float32Array(w * h);
      const tex = new THREE.DataTexture(this.depthBuf, w, h, THREE.RedFormat, THREE.FloatType);
      tex.minFilter = tex.magFilter = THREE.NearestFilter;
      tex.flipY = false;
      this.depth = { texture: tex, uvMatrix: new THREE.Matrix4(), width: 1, height: 1, valid: false };
    }
    const raw = sess.depthDataFormat === 'float32' ? new Float32Array(info.data) : new Uint16Array(info.data);
    const k = info.rawValueToMeters;
    const out = this.depthBuf!;
    let mn = 1e9;
    for (let i = 0; i < out.length; i++) {
      const m = raw[i] * k;
      out[i] = m;
      if (m > 0.05 && m < mn) mn = m;
    }
    const c = out[(h >> 1) * w + (w >> 1)];
    const m = info.normDepthBufferFromNormView.matrix;
    this.depthStats = `${w}x${h} ${sess.depthDataFormat} c=${c.toFixed(2)} min=${mn.toFixed(2)} ` +
      `uv=[${[m[0], m[1], m[4], m[5], m[12], m[13]].map((v) => v.toFixed(2)).join(',')}]`;
    this.depth.texture.needsUpdate = true;
    this.depth.uvMatrix.fromArray(info.normDepthBufferFromNormView.matrix);
    const layer = this.session.renderState.baseLayer;
    this.depth.width = layer?.framebufferWidth ?? window.innerWidth * devicePixelRatio;
    this.depth.height = layer?.framebufferHeight ?? window.innerHeight * devicePixelRatio;
    this.depth.valid = true;
  }

  handFrame(frame?: XRFrame): TexImageSource | null {
    const ref = this.renderer.xr.getReferenceSpace();
    if (frame && ref && this.cameraReader) {
      const view = frame.getViewerPose(ref)?.views[0];
      const img = view ? this.cameraReader.read(view) : null;
      if (img) {
        this.rawCameraFrames++;
        this.handSourceInfo = 'WebXR raw camera access';
        return img;
      }
    }
    // No raw camera access after ~1 s: try getUserMedia once (often blocked while ARCore owns the camera).
    if (this.rawCameraFrames === 0 && this.framesSeen > 60 && !this.triedUserMedia) {
      this.triedUserMedia = true;
      void this.tryUserMedia();
    }
    if (this.video && this.video.readyState >= 2) return this.video;
    return null;
  }

  private async tryUserMedia(): Promise<void> {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false });
      const v = document.createElement('video');
      v.playsInline = true;
      v.muted = true;
      v.srcObject = stream;
      await v.play();
      this.video = v;
      this.handSourceInfo = 'getUserMedia (alongside WebXR)';
    } catch (err) {
      console.warn('[xr] getUserMedia during AR failed', err);
      this.handSourceInfo = 'unavailable in WebXR on this device: use the Hold button';
    }
  }

  imageToNdc(x: number, y: number) {
    return { x: x * 2 - 1, y: 1 - y * 2 };
  }

  viewCamera(): THREE.Camera {
    const xrCam = this.renderer.xr.getCamera();
    return xrCam.cameras.length ? xrCam.cameras[0] : xrCam;
  }

  viewportHeight(): number {
    return this.session.renderState.baseLayer?.framebufferHeight ?? window.innerHeight * devicePixelRatio;
  }

  end(): void {
    void this.session.end().catch(() => undefined);
  }

  private cleanup(): void {
    this.hitTestSource.cancel();
    this.cameraReader?.dispose();
    this.depth?.texture.dispose();
    (this.video?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop());
  }
}
