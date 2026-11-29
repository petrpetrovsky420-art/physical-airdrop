import * as THREE from 'three';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { PackedSplats, SplatFileType, SplatMesh } from '@sparkjsdev/spark';
import { fragmentShader, vertexShader } from './shaders';

export interface CloudUniforms {
  [name: string]: THREE.IUniform;
  uTransition: THREE.IUniform<number>;
  uTime: THREE.IUniform<number>;
  uHand: THREE.IUniform<THREE.Vector3>;
  uSphereRadius: THREE.IUniform<number>;
  uFloorY: THREE.IUniform<number>;
  uArc: THREE.IUniform<number>;
  uPointSize: THREE.IUniform<number>;
  uSphereSize: THREE.IUniform<number>;
  uModelScale: THREE.IUniform<number>;
  uViewportHeight: THREE.IUniform<number>;
  uFlat: THREE.IUniform<number>;
  uFlatDepth: THREE.IUniform<number>;
  uCamPos: THREE.IUniform<THREE.Vector3>;
  uCamFwd: THREE.IUniform<THREE.Vector3>;
  uRevealRadius: THREE.IUniform<number>;
  uNeon: THREE.IUniform<number>;
  uAlpha: THREE.IUniform<number>;
  uDepth: THREE.IUniform<THREE.Texture | null>;
  uDepthUv: THREE.IUniform<THREE.Matrix4>;
  uDepthOn: THREE.IUniform<number>;
  uOccMax: THREE.IUniform<number>;
  uViewport: THREE.IUniform<THREE.Vector2>;
  uDepthViz: THREE.IUniform<number>;
}

/** A reconstructed scene rendered as GPU particles with the AirDrop transition shader. */
export class AirdropCloud {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  readonly uniforms: CloudUniforms;
  /** Radius of the scene's bounding sphere (metres) and its centre in model space. */
  readonly radius: number;
  readonly center: THREE.Vector3;
  /** 'camera': scene origin is where the photo/video camera stood (walk-in scenes); 'center': object in the middle. */
  anchor: 'camera' | 'center' = 'center';
  /** Height of the original photo camera above the floor (m), when known: enables the photo card preview. */
  cameraHeight: number | null = null;
  /** Viewing direction of the original photo camera (levelled scene); the card is built along it. */
  readonly cameraForward = new THREE.Vector3(0, 0, -1);
  /** Gaussian-splat version of the scene (soft, gap-free), shown once the scene has landed. */
  splat: SplatMesh | null = null;

  constructor(geometry: THREE.BufferGeometry, pointSize: number) {
    const n = geometry.getAttribute('position').count;
    const color = geometry.getAttribute('color') ?? new THREE.Float32BufferAttribute(new Float32Array(n * 3).fill(0.8), 3);
    geometry.setAttribute('aColor', color);
    if (!geometry.getAttribute('aSize')) {
      geometry.setAttribute('aSize', new THREE.Float32BufferAttribute(new Float32Array(n).fill(pointSize), 1));
    }
    // Random point inside the unit ball (direction + radius) and a per-point random scalar.
    const sphere = new Float32Array(n * 3);
    const rand = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let x: number, y: number, z: number, l: number;
      do {
        x = Math.random() * 2 - 1; y = Math.random() * 2 - 1; z = Math.random() * 2 - 1;
        l = x * x + y * y + z * z;
      } while (l > 1 || l < 1e-4);
      sphere.set([x, y, z], i * 3);
      rand[i] = Math.random();
    }
    geometry.setAttribute('aSphere', new THREE.BufferAttribute(sphere, 3));
    geometry.setAttribute('aRand', new THREE.BufferAttribute(rand, 1));
    geometry.computeBoundingSphere();
    const bs = geometry.boundingSphere!;
    this.radius = Math.max(bs.radius, 0.05);
    this.center = bs.center.clone();
    // Points move far from their model-space positions during the transition.
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e6);

    this.uniforms = {
      uTransition: { value: 1 },
      uTime: { value: 0 },
      uHand: { value: new THREE.Vector3() },
      uSphereRadius: { value: 0.03 },
      uFloorY: { value: 0 },
      uArc: { value: 1 },
      uPointSize: { value: 1.2 }, // multiplier on the per-point aSize (>1 closes gaps between splats)
      uSphereSize: { value: 0.0022 },
      uModelScale: { value: 1 },
      uViewportHeight: { value: 1000 },
      uFlat: { value: 0 },
      uFlatDepth: { value: 1 },
      uCamPos: { value: new THREE.Vector3() },
      uCamFwd: { value: new THREE.Vector3(0, 0, -1) },
      uRevealRadius: { value: 4 },
      uNeon: { value: 0.15 },
      uAlpha: { value: 1 },
      uDepth: { value: null },
      uDepthUv: { value: new THREE.Matrix4() },
      uDepthOn: { value: 0 },
      uOccMax: { value: 0.8 },
      uViewport: { value: new THREE.Vector2(1, 1) },
      uDepthViz: { value: new URLSearchParams(location.search).has('depthviz') ? 1 : 0 },
    };
    const material = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader,
      fragmentShader,
      depthWrite: true,
      depthTest: true,
    });
    this.points = new THREE.Points(geometry, material);
    this.points.frustumCulled = false;
  }

  /**
   * Build Gaussian splats from the points themselves: one isotropic Gaussian per point, sized from
   * its splat diameter so neighbours overlap into a continuous surface.
   */
  async buildSplats(maxSplats = 200_000): Promise<void> {
    const g = this.points.geometry;
    const pos = g.getAttribute('position');
    const col = g.getAttribute('aColor');
    const size = g.getAttribute('aSize');
    const n = pos.count;
    const step = n > maxSplats ? n / maxSplats : 1;
    const c = new THREE.Vector3();
    const sc = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const color = new THREE.Color();
    const packed = new PackedSplats({
      maxSplats: Math.ceil(n / step),
      construct: (splats) => {
        for (let f = 0; f < n; f += step) {
          const i = Math.floor(f);
          c.set(pos.getX(i), pos.getY(i), pos.getZ(i));
          const sigma = size.getX(i) * 0.42 * Math.sqrt(step);
          sc.set(sigma, sigma, sigma);
          color.setRGB(col.getX(i), col.getY(i), col.getZ(i)); // raw sRGB values, like the PLY colours
          splats.pushSplat(c, sc, q, 0.92, color);
        }
      },
    });
    await packed.initialized;
    this.attachSplat(new SplatMesh({ packedSplats: packed }));
  }

  /** Use a trained 3DGS .ply (video mode on the PC) instead of splats derived from the points. */
  async loadSplatUrl(url: string, maxSplats = 250_000): Promise<void> {
    // The trainer writes the most important (big, opaque) splats first, so a phone-sized budget is
    // simply the first N records (32 bytes each) of the .splat file.
    const res = await fetch(url);
    if (!res.ok) throw new Error(`splat download failed: ${res.status}`);
    let bytes = new Uint8Array(await res.arrayBuffer());
    if (bytes.byteLength > maxSplats * 32) bytes = bytes.slice(0, maxSplats * 32);
    bytes = dropHugeSplats(bytes);
    const mesh = new SplatMesh({ fileBytes: bytes, fileType: SplatFileType.SPLAT, fileName: 'scene.splat' });
    await mesh.initialized;
    this.attachSplat(mesh);
  }

  private attachSplat(mesh: SplatMesh): void {
    this.splat?.removeFromParent();
    this.splat = mesh;
    mesh.visible = false;
    mesh.opacity = 0;
    // Child of the points so it shares every transform (holder scale, re-centring).
    this.points.add(mesh);
  }

  static async load(url: string, pointSize: number, onProgress?: (fraction: number) => void): Promise<AirdropCloud> {
    const loader = new PLYLoader();
    loader.setCustomPropertyNameMapping({ aSize: ['size'] });
    const geometry = await loader.loadAsync(url, (e) => {
      if (onProgress && e.total) onProgress(e.loaded / e.total);
    });
    return new AirdropCloud(geometry, pointSize);
  }

  dispose(): void {
    this.splat?.removeFromParent();
    (this.splat as unknown as { dispose?: () => void } | null)?.dispose?.();
    this.points.geometry.dispose();
    this.points.material.dispose();
  }
}

/** Drop splats wider than MAX_SPLAT_M. A few huge Gaussians close to the camera (e.g. trained from
 * failed/black image areas) cover the whole screen many times over and can crash a phone GPU. */
const MAX_SPLAT_M = 0.6;
function dropHugeSplats(bytes: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  const n = Math.floor(bytes.byteLength / 32);
  const f = new Float32Array(bytes.buffer, bytes.byteOffset, n * 8); // 8 floats per 32-byte record
  const out = new Uint8Array(n * 32);
  let k = 0;
  for (let i = 0; i < n; i++) {
    const sx = f[i * 8 + 3], sy = f[i * 8 + 4], sz = f[i * 8 + 5];
    if (Math.max(sx, sy, sz) > MAX_SPLAT_M || !Number.isFinite(sx + sy + sz)) continue;
    out.set(bytes.subarray(i * 32, i * 32 + 32), k * 32);
    k++;
  }
  return k === n ? bytes : out.slice(0, k * 32);
}
