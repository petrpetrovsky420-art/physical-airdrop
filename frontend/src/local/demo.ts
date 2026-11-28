// Procedural park bench (port of backend/app/pipelines/demo.py) so the demo works without the PC.
import * as THREE from 'three';

class Rng {
  constructor(private s: number) {}
  next(): number {
    // mulberry32
    let t = (this.s += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  range(a: number, b: number): number { return a + (b - a) * this.next(); }
  normal(): number { return Math.sqrt(-2 * Math.log(Math.max(1e-9, this.next()))) * Math.cos(2 * Math.PI * this.next()); }
}

export function buildBenchGeometry(): THREE.BufferGeometry {
  const r = new Rng(7);
  const P: number[] = [];
  const C: number[] = [];
  const add = (x: number, y: number, z: number, rgb: number[], v = 0.08) => {
    const k = 1 + r.normal() * v;
    P.push(x, y, z);
    C.push(...rgb.map((c) => Math.min(1, Math.max(0, (c * k + r.normal() * 6) / 255))));
  };
  const box = (c: number[], s: number[], dens: number, rgb: number[], v = 0.08) => {
    const areas = [s[1] * s[2], s[1] * s[2], s[0] * s[2], s[0] * s[2], s[0] * s[1], s[0] * s[1]];
    const tot = areas.reduce((a, b) => a + b, 0);
    const n = Math.max(12, Math.floor(tot * dens));
    for (let i = 0; i < n; i++) {
      let u = r.next() * tot;
      let face = 0;
      while (u > areas[face] && face < 5) { u -= areas[face]; face++; }
      const p = [r.range(-0.5, 0.5), r.range(-0.5, 0.5), r.range(-0.5, 0.5)];
      p[face >> 1] = face % 2 ? 0.5 : -0.5;
      add(c[0] + p[0] * s[0], c[1] + p[1] * s[1], c[2] + p[2] * s[2], rgb, v);
    }
  };
  const cyl = (b: number[], rad: number, hgt: number, dens: number, rgb: number[], v = 0.08) => {
    const n = Math.max(12, Math.floor(2 * Math.PI * rad * hgt * dens));
    for (let i = 0; i < n; i++) {
      const a = r.range(0, 2 * Math.PI);
      add(b[0] + rad * Math.cos(a), b[1] + r.range(0, hgt), b[2] + rad * Math.sin(a), rgb, v);
    }
  };
  const blob = (c: number[], rad: number, n: number, rgb: number[], v = 0.15) => {
    for (let i = 0; i < n; i++) {
      const d = new THREE.Vector3(r.normal(), r.normal(), r.normal()).normalize();
      const rr = rad * (0.75 + 0.25 * r.next()) * (1 + 0.15 * Math.sin(5 * d.x) * Math.cos(4 * d.z));
      add(c[0] + d.x * rr, c[1] + d.y * rr, c[2] + d.z * rr, rgb, v);
    }
  };
  const D = 9000;
  for (let i = 0; i < 70000; i++) {
    const rad = 2.2 * Math.sqrt(r.next());
    const a = r.range(0, 2 * Math.PI);
    const x = rad * Math.cos(a);
    const z = rad * Math.sin(a);
    const path = Math.abs(z - 0.55) < 0.35;
    const k = path ? 0.8 + 0.3 * r.next() : 0.75 + 0.5 * r.next();
    P.push(x, Math.max(0, r.normal() * 0.006), z);
    C.push(...(path ? [170, 160, 140] : [62, 128, 48]).map((c) => Math.min(1, (c * k) / 255)));
    if (!path && r.next() < 0.12) add(x, r.range(0.01, 0.07), z, [80, 150, 55], 0.2);
  }
  const flowers = [[230, 60, 80], [250, 220, 60], [240, 240, 250], [160, 90, 220]];
  for (let i = 0; i < 40; i++) {
    const a = r.range(0, 2 * Math.PI);
    const rad = r.range(1, 2.1);
    const z = rad * Math.sin(a);
    if (Math.abs(z - 0.55) < 0.4) continue;
    blob([rad * Math.cos(a), 0.08, z], 0.025, 60, flowers[(r.next() * 4) | 0], 0.05);
  }
  const wood = [150, 95, 50];
  const iron = [35, 38, 40];
  for (let i = 0; i < 5; i++) box([0, 0.45, -0.2 + i * 0.1], [1.6, 0.035, 0.075], D, wood);
  for (let i = 0; i < 4; i++) {
    const y = 0.58 + i * 0.11;
    box([0, y, -0.25 - (y - 0.55) * 0.18], [1.6, 0.08, 0.03], D, wood);
  }
  for (const x of [-0.68, 0.68]) {
    box([x, 0.22, 0.12], [0.05, 0.44, 0.05], D, iron, 0.04);
    box([x, 0.45, -0.28], [0.05, 0.9, 0.05], D, iron, 0.04);
    box([x, 0.43, -0.05], [0.05, 0.04, 0.48], D, iron, 0.04);
    box([x, 0.66, -0.06], [0.06, 0.035, 0.46], D, iron, 0.04);
    box([x, 0.55, 0.15], [0.04, 0.22, 0.04], D, iron, 0.04);
    box([x, 0.06, -0.08], [0.05, 0.04, 0.42], D, iron, 0.04);
  }
  cyl([1.35, 0, -0.5], 0.045, 2.4, D, [30, 32, 35], 0.04);
  blob([1.35, 2.48, -0.5], 0.13, 2500, [255, 230, 160], 0.03);
  cyl([-1.4, 0, -1.0], 0.09, 1.5, D, [95, 70, 45], 0.1);
  for (const [dx, dy, dz, rad] of [[0, 2.0, 0, 0.6], [0.35, 1.8, 0.2, 0.42], [-0.35, 1.85, -0.15, 0.45], [0.05, 2.35, -0.1, 0.4]]) {
    blob([-1.4 + dx, dy, -1.0 + dz], rad, 9000, [55, 120, 45], 0.25);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
  return g;
}
