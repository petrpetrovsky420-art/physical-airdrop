import * as THREE from 'three';
import type { ARBackend } from './backend-types';

/** Virtual ground plane height relative to the phone (spec: y = -1.4 m). */
export const FALLBACK_FLOOR_Y = -1.4;

/**
 * Gyroscope/accelerometer camera rotation (port of three.js' former DeviceOrientationControls),
 * with the initial compass heading zeroed so the scene starts in front of the user.
 */
class OrientationLook {
  active = false;
  private alpha = 0;
  private beta = 0;
  private gamma = 0;
  private yawOffset: number | null = null;
  private readonly euler = new THREE.Euler();
  private readonly q0 = new THREE.Quaternion();
  private readonly q1 = new THREE.Quaternion(-Math.sqrt(0.5), 0, 0, Math.sqrt(0.5)); // -90deg about X
  private readonly zee = new THREE.Vector3(0, 0, 1);
  private readonly yawQ = new THREE.Quaternion();
  private readonly fwd = new THREE.Vector3();

  private readonly onOrientation = (e: DeviceOrientationEvent) => {
    if (e.alpha === null || e.beta === null || e.gamma === null) return;
    this.alpha = THREE.MathUtils.degToRad(e.alpha);
    this.beta = THREE.MathUtils.degToRad(e.beta);
    this.gamma = THREE.MathUtils.degToRad(e.gamma);
    this.active = true;
  };

  constructor() {
    window.addEventListener('deviceorientation', this.onOrientation);
  }

  apply(camera: THREE.Camera): void {
    if (!this.active) return;
    const orient = THREE.MathUtils.degToRad(screen.orientation?.angle ?? (window as unknown as { orientation?: number }).orientation ?? 0);
    const q = camera.quaternion;
    this.euler.set(this.beta, this.alpha, -this.gamma, 'YXZ');
    q.setFromEuler(this.euler);
    q.multiply(this.q1);
    q.multiply(this.q0.setFromAxisAngle(this.zee, -orient));
    if (this.yawOffset === null) {
      this.fwd.set(0, 0, -1).applyQuaternion(q);
      this.yawOffset = Math.atan2(-this.fwd.x, -this.fwd.z);
      this.yawQ.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -this.yawOffset);
    }
    q.premultiply(this.yawQ);
  }

  dispose(): void {
    window.removeEventListener('deviceorientation', this.onOrientation);
  }
}

/**
 * Preview mode for devices without WebXR AR (Android phones without ARCore, desktop Chrome for testing):
 * getUserMedia rear-camera background + gyro rotation + virtual floor. Not true AR (rotation only).
 */
export class FallbackBackend implements ARBackend {
  readonly kind = 'fallback' as const;
  floorHit: THREE.Vector3 | null = null;
  handSourceInfo = 'rear camera (getUserMedia)';

  readonly camera: THREE.PerspectiveCamera;
  private readonly look = new OrientationLook();
  private readonly hit = new THREE.Vector3();
  private readonly ray = new THREE.Ray();
  private readonly plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -FALLBACK_FLOOR_Y);
  private yaw = 0;
  private pitch = -0.35;
  private readonly keys = new Set<string>();
  private lastT = performance.now();
  private pointer: { id: number; x: number; y: number } | null = null;
  private readonly disposers: (() => void)[] = [];

  private constructor(private readonly video: HTMLVideoElement, private readonly stream: MediaStream,
                      private readonly renderer: THREE.WebGLRenderer, stage: HTMLElement) {
    this.camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 100);
    this.camera.position.set(0, 0, 0);
    const resize = () => {
      this.camera.aspect = window.innerWidth / window.innerHeight;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(window.innerWidth, window.innerHeight);
    };
    resize();
    this.listen(window, 'resize', resize);
    // One-finger drag on the 3D view: walk (when the gyro steers) or look around (desktop / no gyro).
    this.listen(stage, 'pointerdown', (e: PointerEvent) => { this.pointer = { id: e.pointerId, x: e.clientX, y: e.clientY }; });
    this.listen(window, 'pointerup', () => { this.pointer = null; });
    this.listen(window, 'pointercancel', () => { this.pointer = null; });
    this.listen(stage, 'pointermove', (e: PointerEvent) => {
      if (!this.pointer || this.pointer.id !== e.pointerId) return;
      const dx = e.clientX - this.pointer.x;
      const dy = e.clientY - this.pointer.y;
      this.pointer.x = e.clientX;
      this.pointer.y = e.clientY;
      if (this.look.active) this.walk(-dx * 0.01, dy * 0.01);
      else {
        this.yaw -= dx * 0.005;
        this.pitch = THREE.MathUtils.clamp(this.pitch - dy * 0.005, -1.5, 1.5);
      }
    });
    this.listen(window, 'keydown', (e: KeyboardEvent) => this.keys.add(e.key.toLowerCase()));
    this.listen(window, 'keyup', (e: KeyboardEvent) => this.keys.delete(e.key.toLowerCase()));
  }

  private listen<K extends string>(target: EventTarget, type: K, fn: (e: never) => void): void {
    target.addEventListener(type, fn as EventListener);
    this.disposers.push(() => target.removeEventListener(type, fn as EventListener));
  }

  static async start(video: HTMLVideoElement, renderer: THREE.WebGLRenderer, stage: HTMLElement): Promise<FallbackBackend> {
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
    } catch (err) {
      throw new Error(`Camera access failed (${(err as Error).name}). The page must be opened over HTTPS and camera permission allowed.`);
    }
    video.srcObject = stream;
    video.classList.add('on');
    await video.play().catch(() => undefined);
    return new FallbackBackend(video, stream, renderer, stage);
  }

  /** Move in the horizontal plane relative to the current heading. */
  private walk(right: number, forward: number): void {
    const f = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
    f.y = 0;
    if (f.lengthSq() < 1e-6) return;
    f.normalize();
    const r = new THREE.Vector3(-f.z, 0, f.x);
    this.camera.position.addScaledVector(f, forward).addScaledVector(r, right);
  }

  update(): void {
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastT) / 1000);
    this.lastT = now;
    if (this.look.active) this.look.apply(this.camera);
    else this.camera.quaternion.setFromEuler(new THREE.Euler(this.pitch, this.yaw, 0, 'YXZ'));
    const speed = 1.2 * dt;
    if (this.keys.has('w')) this.walk(0, speed);
    if (this.keys.has('s')) this.walk(0, -speed);
    if (this.keys.has('a')) this.walk(-speed, 0);
    if (this.keys.has('d')) this.walk(speed, 0);
    this.camera.updateMatrixWorld();

    this.ray.origin.copy(this.camera.position);
    this.ray.direction.set(0, 0, -1).applyQuaternion(this.camera.quaternion);
    const p = this.ray.intersectPlane(this.plane, this.hit);
    this.floorHit = p && p.distanceTo(this.camera.position) < 15 ? p : null;
  }

  handFrame(): TexImageSource | null {
    return this.video.readyState >= 2 ? this.video : null;
  }

  /** Account for the object-fit: cover crop of the camera <video>. */
  imageToNdc(x: number, y: number) {
    const vw = this.video.videoWidth || 1;
    const vh = this.video.videoHeight || 1;
    const sw = window.innerWidth;
    const sh = window.innerHeight;
    const s = Math.max(sw / vw, sh / vh);
    const px = (sw - vw * s) / 2 + x * vw * s;
    const py = (sh - vh * s) / 2 + y * vh * s;
    return { x: (px / sw) * 2 - 1, y: 1 - (py / sh) * 2 };
  }

  viewCamera(): THREE.Camera {
    return this.camera;
  }

  viewportHeight(): number {
    return this.renderer.getDrawingBufferSize(new THREE.Vector2()).y;
  }

  get gyroActive(): boolean {
    return this.look.active;
  }

  end(): void {
    this.stream.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
    this.video.classList.remove('on');
    this.look.dispose();
    this.disposers.forEach((d) => d());
  }
}
