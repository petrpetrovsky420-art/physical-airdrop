import * as THREE from 'three';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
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
  uRevealRadius: THREE.IUniform<number>;
  uNeon: THREE.IUniform<number>;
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
      uRevealRadius: { value: 4 },
      uNeon: { value: 0.15 },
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

  static async load(url: string, pointSize: number, onProgress?: (fraction: number) => void): Promise<AirdropCloud> {
    const loader = new PLYLoader();
    loader.setCustomPropertyNameMapping({ aSize: ['size'] });
    const geometry = await loader.loadAsync(url, (e) => {
      if (onProgress && e.total) onProgress(e.loaded / e.total);
    });
    return new AirdropCloud(geometry, pointSize);
  }

  dispose(): void {
    this.points.geometry.dispose();
    this.points.material.dispose();
  }
}
