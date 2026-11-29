import * as THREE from 'three';
import type { ARBackend } from './backend-types';
import type { AirdropCloud } from './cloud';

export type AirdropState = 'preview' | 'grabbing' | 'grabbed' | 'ungrabbing' | 'throwing' | 'dropping' | 'placed';

export const DROP_DURATION = 1.8; // seconds: the scene grows outwards from the landing point
const THROW_DURATION = 0.4; // particle cluster flies from the hand to the floor
const CARD_WIDTH = 0.16; // floating photo card width (m)
const CARD_DEPTH = 1.0; // photo plane distance used to build the card (model metres)
const GRAB_DURATION = 0.45;
const HOLD_DISTANCE = 0.35; // where the particle cluster floats in front of the phone (m)
const MINIATURE_SIZE = 0.09; // miniature bounding radius (m)

export interface HudCallbacks {
  status(state: AirdropState, hint: string): void;
  placed(isPlaced: boolean): void;
}

/**
 * The Physical AirDrop interaction, driven by the touch screen: photo card / miniature preview ->
 * tap "Drop" (collapses into a particle cluster in front of the phone, which flies to the floor) ->
 * the scene grows out of the landing spot at 1:1. One-finger drag rotates, pinch scales.
 */
export class AirdropExperience {
  state: AirdropState = 'preview';

  private readonly holder = new THREE.Group();
  private readonly reticle: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private readonly cursor: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  private readonly handWorld = new THREE.Vector3();
  private readonly handLocal = new THREE.Vector3(0, -0.08, -HOLD_DISTANCE); // camera space
  private autoThrow = false;
  /** Touch adjustments: extra yaw (rad) and scale factor on top of the automatic placement. */
  private userYaw = 0;
  private userScale = 1;
  private baseScale = 1;
  private animStart = 0;
  private animFrom = 1;
  private readonly tmpV = new THREE.Vector3();
  private readonly tmpQ = new THREE.Quaternion();
  private readonly t0 = performance.now();
  private lastHudKey = '';
  private returnToPreview = false;
  private needsPlacement = true;
  private readonly throwFrom = new THREE.Vector3();
  private readonly throwTo = new THREE.Vector3();
  private throwYaw = 0;

  constructor(
    private readonly scene: THREE.Scene,
    private readonly cloud: AirdropCloud,
    readonly backend: ARBackend,
    private readonly hud: HudCallbacks,
  ) {
    this.holder.add(cloud.points);
    scene.add(this.holder);

    this.reticle = new THREE.Mesh(
      new THREE.RingGeometry(0.09, 0.115, 40).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0x19e3ff, transparent: true, opacity: 0.85, depthWrite: false }),
    );
    this.reticle.visible = false;
    scene.add(this.reticle);

    this.cursor = new THREE.Mesh(
      new THREE.SphereGeometry(0.008, 12, 8),
      new THREE.MeshBasicMaterial({ color: 0x00ff88, transparent: true, opacity: 0.9 }),
    );
    this.cursor.visible = false;
    scene.add(this.cursor);

    this.enterPreview();
  }

  private elapsed(): number {
    return (performance.now() - this.t0) / 1000;
  }

  // ---- touch input -----------------------------------------------------------------------
  /** Main button: drop the preview into the room, or pick the placed scene up again. */
  primaryAction(): void {
    if (this.state === 'preview') {
      this.autoThrow = true;
      this.startGrab();
    } else if (this.state === 'placed') {
      this.returnToPreview = true;
      this.startGrab();
    }
  }

  /** One-finger drag: turn the miniature / the placed scene around its vertical axis. */
  rotateBy(rad: number): void {
    if (this.state !== 'preview' && this.state !== 'placed') return;
    if (this.isCard() && this.state === 'preview') return; // the card always faces you
    this.userYaw += rad;
    this.holder.rotateY(rad);
  }

  /** Two-finger pinch: scale the miniature / the placed scene (around its anchor point). */
  scaleBy(f: number): void {
    if (this.state !== 'preview' && this.state !== 'placed') return;
    const min = this.state === 'placed' ? 0.02 : 0.3;
    const max = this.state === 'placed' ? 3 : 6;
    this.userScale = THREE.MathUtils.clamp(this.userScale * f, min, max);
    this.applyScale();
  }

  /** Double tap: back to the automatic size and orientation. */
  resetView(): void {
    if (this.state !== 'preview' && this.state !== 'placed') return;
    this.holder.rotateY(-this.userYaw);
    this.userYaw = 0;
    this.userScale = 1;
    this.applyScale();
  }

  private applyScale(): void {
    const s = this.baseScale * this.userScale;
    this.holder.scale.setScalar(s);
    this.cloud.uniforms.uModelScale.value = s;
  }

  // ---- per frame -------------------------------------------------------------------------
  tick(frame?: XRFrame): void {
    const t = this.elapsed();
    const u = this.cloud.uniforms;
    u.uTime.value = t;
    this.backend.update(frame);
    const cam = this.backend.viewCamera();
    u.uViewportHeight.value = this.backend.viewportHeight();
    const d = this.backend.depth;
    u.uDepthOn.value = d && d.valid ? 1 : 0;
    if (d && d.valid) {
      u.uDepth.value = d.texture;
      u.uDepthUv.value.copy(d.uvMatrix);
      u.uViewport.value.set(d.width, d.height);
    }

    // The particle cluster floats just in front of the phone.
    cam.updateMatrixWorld();
    this.handWorld.copy(this.handLocal).applyMatrix4(cam.matrixWorld);
    this.cursor.visible = false;

    const floor = this.backend.floorHit;
    this.reticle.visible = !!floor && this.state !== 'dropping' && this.state !== 'throwing' && this.state !== 'placed';
    if (floor) this.reticle.position.copy(floor);
    this.reticle.material.color.set(this.state === 'grabbed' ? 0x00ff88 : 0x19e3ff);
    this.reticle.material.opacity = 0.6 + 0.3 * Math.sin(t * 5);

    switch (this.state) {
      case 'preview':
        if (this.isCard()) this.followCard(cam);
        else if (this.needsPlacement) this.placeMiniature(cam);
        break;
      case 'placed':
        break;
      case 'grabbing': {
        u.uHand.value.copy(this.handWorld);
        const k = Math.min(1, (t - this.animStart) / GRAB_DURATION);
        u.uTransition.value = this.animFrom * (1 - k);
        if (k >= 1) {
          this.state = 'grabbed';
          if (this.autoThrow) {
            this.autoThrow = false;
            this.startThrow(cam, floor);
          } else if (this.returnToPreview) {
            this.returnToPreview = false;
            this.state = 'ungrabbing';
            this.enterPreview();
          }
        }
        break;
      }
      case 'grabbed': {
        u.uHand.value.copy(this.handWorld);
        break;
      }
      case 'throwing': {
        // Arc from the hand down to the landing spot.
        const k = Math.min(1, (t - this.animStart) / THROW_DURATION);
        const e = k * (2 - k);
        u.uHand.value.lerpVectors(this.throwFrom, this.throwTo, e);
        u.uHand.value.y += Math.sin(Math.PI * k) * 0.25;
        if (k >= 1) this.startDrop(this.throwTo, this.throwYaw);
        break;
      }
      case 'ungrabbing': {
        if (this.isCard()) this.followCard(cam);
        else if (this.needsPlacement) this.placeMiniature(cam);
        u.uHand.value.copy(this.handWorld);
        const k = Math.min(1, (t - this.animStart) / GRAB_DURATION);
        u.uTransition.value = this.animFrom + (1 - this.animFrom) * k;
        if (k >= 1) this.state = 'preview';
        break;
      }
      case 'dropping': {
        const k = Math.min(1, (t - this.animStart) / DROP_DURATION);
        u.uTransition.value = k; // shader applies the ease-out cubic
        // Last stretch: particles dissolve into the Gaussian splats.
        this.setSplatMix(THREE.MathUtils.smoothstep(k, 0.72, 1.0));
        if (k >= 1) {
          this.state = 'placed';
          this.hud.placed(true);
        }
        break;
      }
    }
    this.updateHud(!!floor);
  }

  private enterPreview(): void {
    const u = this.cloud.uniforms;
    this.setSplatMix(0);
    this.animStart = this.elapsed();
    this.animFrom = u.uTransition.value;
    if (this.state !== 'ungrabbing') {
      this.state = 'preview';
      u.uTransition.value = 1;
    }
    u.uArc.value = 0;
    this.userScale = 1;
    this.userYaw = 0;
    const h = this.cloud.cameraHeight;
    if (this.cloud.anchor === 'camera' && h !== null) {
      // Photo card: the scene squashed back into its photo, floating in front of you.
      const camPos = new THREE.Vector3(0, h, 0);
      u.uFlat.value = 1;
      u.uFlatDepth.value = CARD_DEPTH;
      u.uCamPos.value.copy(camPos);
      u.uCamFwd.value.copy(this.cloud.cameraForward);
      const s = CARD_WIDTH / (2 * CARD_DEPTH * Math.tan((33 * Math.PI) / 180));
      this.baseScale = s;
      this.holder.scale.setScalar(s);
      u.uModelScale.value = s;
      this.cloud.points.position.set(0, -h, CARD_DEPTH);
    } else {
      u.uFlat.value = 0;
      const s = MINIATURE_SIZE / this.cloud.radius;
      this.baseScale = s;
      this.holder.scale.setScalar(s);
      u.uModelScale.value = s;
      this.cloud.points.position.copy(this.cloud.center).multiplyScalar(-1);
    }
    this.needsPlacement = true;
    this.hud.placed(false);
  }

  /**
   * Put the miniature once, ~55 cm ahead of the phone and slightly below eye level, upright and
   * facing the user. It then stays fixed in the room so you can walk around and look at it.
   */
  private placeMiniature(cam: THREE.Camera): void {
    cam.updateMatrixWorld();
    cam.matrixWorld.decompose(this.tmpV, this.tmpQ, new THREE.Vector3());
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.tmpQ);
    fwd.y = 0;
    if (fwd.lengthSq() < 1e-4) fwd.set(0, 0, -1);
    fwd.normalize();
    const card = this.cloud.uniforms.uFlat.value > 0.5;
    this.holder.position.copy(this.tmpV).addScaledVector(fwd, card ? 0.5 : 0.55);
    this.holder.position.y -= card ? 0.08 : 0.15;
    // Front of the scene (+Z, the side the photo was taken from) faces the user.
    this.holder.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(-fwd.x, -fwd.z));
    this.needsPlacement = false;
  }

  /** 0 = particles only, 1 = Gaussian splats only (when the scene has them). */
  private setSplatMix(m: number): void {
    const splat = this.cloud.splat;
    if (!splat) m = 0;
    if (splat) {
      splat.visible = m > 0.001;
      splat.opacity = m;
    }
    this.cloud.uniforms.uAlpha.value = 1 - m;
    this.cloud.points.material.visible = m < 0.999;
  }

  private isCard(): boolean {
    return this.cloud.uniforms.uFlat.value > 0.5;
  }

  /**
   * The photo card floats ~45 cm in front of the phone, slightly low, always turned towards you
   * (it lags a little behind the phone, like a held photo).
   */
  private followCard(cam: THREE.Camera): void {
    cam.updateMatrixWorld();
    cam.matrixWorld.decompose(this.tmpV, this.tmpQ, new THREE.Vector3());
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.tmpQ);
    fwd.y = Math.max(-0.6, Math.min(0.3, fwd.y));
    fwd.normalize();
    const target = this.tmpV.clone().addScaledVector(fwd, 0.45);
    target.y -= 0.06;
    const snap = this.needsPlacement || this.holder.position.distanceTo(target) > 1.5;
    this.holder.position.lerp(target, snap ? 1 : 0.12);
    const yaw = Math.atan2(this.tmpV.x - this.holder.position.x, this.tmpV.z - this.holder.position.z);
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
    if (snap) this.holder.quaternion.copy(q);
    else this.holder.quaternion.slerp(q, 0.15);
    this.needsPlacement = false;
  }

  private startGrab(): void {
    const u = this.cloud.uniforms;
    this.setSplatMix(0);
    this.animStart = this.elapsed();
    this.animFrom = u.uTransition.value;
    u.uArc.value = 0;
    u.uHand.value.copy(this.handWorld);
    this.state = 'grabbing';
    this.hud.placed(false);
    navigator.vibrate?.(30);
  }

  /**
   * Let go: the particle cluster flies from the hand to the floor just in front of you. For photo
   * scenes the landing spot is where the photo was taken, so you end up standing inside the scene.
   */
  private startThrow(cam: THREE.Camera, floor: THREE.Vector3 | null): void {
    cam.updateMatrixWorld();
    const camPos = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(new THREE.Quaternion().setFromRotationMatrix(cam.matrixWorld));
    fwd.y = 0;
    if (fwd.lengthSq() < 1e-4) fwd.set(0, 0, -1);
    fwd.normalize();
    const floorY = floor ? floor.y : camPos.y - 1.4;
    const ahead = this.cloud.anchor === 'camera' ? 0.35 : this.cloud.radius + 0.6;
    this.throwTo.copy(camPos).addScaledVector(fwd, ahead);
    this.throwTo.y = floorY;
    this.throwFrom.copy(this.handWorld);
    // Front of the scene (+Z) faces back towards the user.
    this.throwYaw = Math.atan2(-fwd.x, -fwd.z);
    this.cloud.uniforms.uArc.value = 0;
    this.animStart = this.elapsed();
    this.state = 'throwing';
    navigator.vibrate?.(15);
  }

  private startDrop(landing: THREE.Vector3, yaw: number): void {
    const u = this.cloud.uniforms;
    // Re-anchor the scene at 1:1 on the floor. All points are still inside the cluster
    // (uTransition = 0), so the jump is invisible.
    this.holder.position.copy(landing);
    this.holder.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
    this.holder.scale.setScalar(1);
    this.baseScale = 1;
    this.userScale = 1;
    this.userYaw = 0;
    this.cloud.points.position.set(0, 0, 0);
    u.uFlat.value = 0;
    u.uModelScale.value = 1;
    u.uFloorY.value = landing.y;
    u.uArc.value = 1;
    u.uHand.value.copy(landing);
    u.uRevealRadius.value = Math.max(2, Math.min(this.cloud.radius * 1.5, 8));
    u.uTransition.value = 0;
    this.animStart = this.elapsed();
    this.state = 'dropping';
    navigator.vibrate?.([20, 40, 60]);
  }

  private updateHud(hasFloor: boolean): void {
    const hints: Record<AirdropState, string> = {
      preview: this.cloud.uniforms.uFlat.value > 0.5
        ? 'Tap Drop to throw the photo onto the floor in front of you.'
        : 'Drag to turn it, pinch with two fingers to resize. Tap Drop to throw it onto the floor.',
      grabbing: 'Grabbing…',
      grabbed: '',
      ungrabbing: '',
      throwing: '',
      dropping: 'Expanding to life size…',
      placed: this.cloud.anchor === 'camera'
        ? 'You are standing where it was filmed. Walk in. Drag to turn, pinch to resize, double-tap to reset.'
        : 'Walk around it. Drag to turn, pinch to resize, double-tap to reset.',
    };
    const key = `${this.state}|${hasFloor}`;
    if (key === this.lastHudKey) return;
    this.lastHudKey = key;
    this.hud.status(this.state, hints[this.state]);
  }

  /** One-line state dump for the ?debug overlay (DevTools disconnects during immersive sessions). */
  debugInfo(renderer: THREE.WebGLRenderer): string {
    const cam = this.backend.viewCamera();
    const c = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
    const h = new THREE.Vector3();
    this.holder.getWorldPosition(h);
    const u = this.cloud.uniforms;
    const f = (v: THREE.Vector3) => v.toArray().map((x) => x.toFixed(2)).join(',');
    const gl = renderer.getContext();
    return `${this.backend.kind} ${this.state} xr=${renderer.xr.isPresenting} cams=${renderer.xr.getCamera().cameras.length}\n` +
      `cam ${f(c)} holder ${f(h)} s=${this.holder.scale.x.toFixed(3)} inScene=${!!this.holder.parent}\n` +
      `pts=${this.cloud.points.geometry.getAttribute('position').count} t=${u.uTransition.value.toFixed(2)} vh=${u.uViewportHeight.value} ` +
      `ps=${u.uPointSize.value.toFixed(4)} ms=${u.uModelScale.value.toFixed(3)} floor=${this.backend.floorHit ? f(this.backend.floorHit) : '-'}\n` +
      `gl err=${gl.getError()} hand=${this.backend.handSourceInfo} depth=${this.backend.depth?.valid ? 'on' : 'off'} ${this.backend.depthStats ?? ''}`;
  }

  dispose(): void {
    this.scene.remove(this.holder, this.reticle, this.cursor);
    this.holder.remove(this.cloud.points);
    this.reticle.geometry.dispose();
    this.reticle.material.dispose();
    this.cursor.geometry.dispose();
    this.cursor.material.dispose();
  }
}
