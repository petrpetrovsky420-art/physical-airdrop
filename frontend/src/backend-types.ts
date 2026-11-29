import type * as THREE from 'three';

/** Common surface of the two AR implementations (native WebXR, and camera+gyro fallback). */
export interface ARBackend {
  readonly kind: 'webxr' | 'fallback';
  /** World-space point where the centre-of-screen ray meets the floor this frame, or null. */
  readonly floorHit: THREE.Vector3 | null;
  /** Human readable note on how hand tracking gets camera frames (or why it can't). */
  handSourceInfo: string;
  update(frame?: XRFrame): void;
  /** Camera-image source for MediaPipe this frame (may be null if unavailable). */
  handFrame(frame?: XRFrame): TexImageSource | null;
  /** Normalized camera-image coordinates (0..1, top-left origin) -> NDC of the rendered view. */
  imageToNdc(x: number, y: number): { x: number; y: number };
  /** Camera whose pose/projection matches what the user sees. */
  viewCamera(): THREE.Camera;
  viewportHeight(): number;
  /** Real-world depth (metres) for occluding points by the user's hand; null when the phone has none. */
  readonly depthStats?: string;
  readonly depth?: { texture: THREE.Texture; uvMatrix: THREE.Matrix4; width: number; height: number; valid: boolean } | null;
  end(): void;
}
