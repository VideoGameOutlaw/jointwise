/** Two-ink line drawing on any 2D context: paper-filled solids, dashed guides, callouts, and a small perspective camera. */
import { type Pose, type V3, papply, sub3 } from '../../src/math/lie.ts';
import type { Convex } from '../../src/plan/gjk.ts';

/** The slice of CanvasRenderingContext2D the drawings use, so they also run against an SVG recorder. */
export interface Ctx {
  lineWidth: number; strokeStyle: unknown; fillStyle: unknown; font: string; textAlign: string; textBaseline: string; lineCap: string; lineJoin: string; globalAlpha: number;
  beginPath(): void; moveTo(x: number, y: number): void; lineTo(x: number, y: number): void; closePath(): void; stroke(): void; fill(): void;
  setLineDash(d: number[]): void; fillText(s: string, x: number, y: number): void; measureText(s: string): { width: number };
  clearRect(x: number, y: number, w: number, h: number): void; fillRect(x: number, y: number, w: number, h: number): void;
}
export const INK = '#1f2d3d', FAINT = '#9aa4a8', PALE = '#d9d6c8', PAPER = '#f4f0e4', RED = '#cf3f24', TINT = '#f2c9b8', WASH = '#e6e1d1';
export const FONT = '"Helvetica Neue", Helvetica, Arial, sans-serif';

export interface Stroke { color?: string; width?: number; dash?: number[]; fill?: string; alpha?: number; close?: boolean }
export class Camera {
  yaw = -0.9;
  pitch = 0.42;
  dist = 2.15;
  target: V3 = [0, 0, 0.4];
  focal = 1.5;
  cx = 0; cy = 0; size = 100;
  fit(w: number, h: number): void { this.cx = w / 2; this.cy = h / 2; this.size = Math.min(w, h * 1.15) / 2; }
  private basis(): { f: V3; r: V3; u: V3 } {
    const c = Math.cos(this.pitch), f: V3 = [-Math.cos(this.yaw) * c, -Math.sin(this.yaw) * c, -Math.sin(this.pitch)], r: V3 = [-Math.sin(this.yaw), Math.cos(this.yaw), 0];
    return { f, r, u: [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]] };
  }
  get eye(): V3 { const { f } = this.basis(); return [this.target[0] - f[0] * this.dist, this.target[1] - f[1] * this.dist, this.target[2] - f[2] * this.dist]; }
  /** Screen x, y, depth, and pixels per metre at that depth. */
  project(p: V3): { x: number; y: number; z: number; k: number } {
    const { f, r, u } = this.basis(), d = sub3(p, this.eye), z = Math.max(0.05, d[0] * f[0] + d[1] * f[1] + d[2] * f[2]), k = (this.size * this.focal) / z;
    return { x: this.cx + k * (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]), y: this.cy - k * (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]), z, k };
  }
  /** World ray through a screen point. */
  ray(x: number, y: number): { o: V3; d: V3 } {
    const { f, r, u } = this.basis(), a = (x - this.cx) / (this.size * this.focal), b = -(y - this.cy) / (this.size * this.focal);
    return { o: this.eye, d: [f[0] + a * r[0] + b * u[0], f[1] + a * r[1] + b * u[1], f[2] + a * r[2] + b * u[2]] };
  }
  /** Point on the horizontal plane z = h under the screen point, or null. */
  ground(x: number, y: number, h = 0): V3 | null {
    const { o, d } = this.ray(x, y);
    if (Math.abs(d[2]) < 1e-6) return null;
    const t = (h - o[2]) / d[2];
    return t > 0 && t < 40 ? [o[0] + t * d[0], o[1] + t * d[1], h] : null;
  }
  /** Moves a point parallel to the picture plane by a screen displacement. */
  slide(p: V3, dx: number, dy: number): V3 {
    const { r, u } = this.basis(), k = 1 / this.project(p).k;
    return [0, 1, 2].map((i) => p[i] + k * (dx * r[i] - dy * u[i])) as V3;
  }
}

export class Pen {
  readonly c: Ctx;
  w = 0; h = 0;
  cam = new Camera();
  private queue: { z: number; draw: () => void }[] = [];
  constructor(c: Ctx) { this.c = c; }
  begin(w: number, h: number): void {
    this.w = w; this.h = h;
    this.c.clearRect(0, 0, w, h);
    this.c.fillStyle = PAPER; this.c.fillRect(0, 0, w, h);
    this.c.lineCap = 'round'; this.c.lineJoin = 'round';
  }
  poly(pts: ArrayLike<number>[], s: Stroke = {}): void {
    const { c } = this;
    if (pts.length < 2) return;
    c.globalAlpha = s.alpha ?? 1;
    c.beginPath();
    c.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]);
    if (s.close) c.closePath();
    if (s.fill) { c.fillStyle = s.fill; c.fill(); }
    if (s.width !== 0) { c.strokeStyle = s.color ?? INK; c.lineWidth = s.width ?? 1.5; c.setLineDash(s.dash ?? []); c.stroke(); c.setLineDash([]); }
    c.globalAlpha = 1;
  }
  circle(x: number, y: number, r: number, s: Stroke = {}): void {
    const n = Math.max(10, Math.min(48, Math.round(r * 1.5) + 8)), p: number[][] = [];
    for (let i = 0; i < n; i++) p.push([x + r * Math.cos((2 * Math.PI * i) / n), y + r * Math.sin((2 * Math.PI * i) / n)]);
    this.poly(p, { ...s, close: true });
  }
  text(t: string, x: number, y: number, o: { size?: number; weight?: number; color?: string; align?: string; base?: string } = {}): void {
    const { c } = this;
    c.font = `${o.weight ?? 500} ${o.size ?? 12}px ${FONT}`;
    c.fillStyle = o.color ?? INK; c.textAlign = o.align ?? 'left'; c.textBaseline = o.base ?? 'alphabetic';
    c.fillText(t, x, y);
  }
  /** Numbered bubble with a leader, as in an assembly manual. */
  callout(n: string, x: number, y: number, tx: number, ty: number): void {
    const a = Math.atan2(ty - y, tx - x);
    this.poly([[x + 11 * Math.cos(a), y + 11 * Math.sin(a)], [tx, ty]], { width: 1 });
    this.circle(tx, ty, 1.8, { fill: INK, width: 0 });
    this.circle(x, y, 11, { fill: PAPER, width: 1.3 });
    this.text(n, x, y + 0.5, { size: 11, weight: 700, align: 'center', base: 'middle' });
  }
  arrow(x0: number, y0: number, x1: number, y1: number, s: Stroke = {}): void {
    const a = Math.atan2(y1 - y0, x1 - x0), l = Math.min(9, Math.hypot(x1 - x0, y1 - y0) * 0.5);
    this.poly([[x0, y0], [x1 - l * 0.8 * Math.cos(a), y1 - l * 0.8 * Math.sin(a)]], s);
    this.poly([[x1, y1], [x1 - l * Math.cos(a - 0.4), y1 - l * Math.sin(a - 0.4)], [x1 - l * Math.cos(a + 0.4), y1 - l * Math.sin(a + 0.4)]], { fill: s.color ?? INK, width: 0, close: true });
  }

  /* three dimensions: solids are queued and painted back to front */
  line3(p: V3[], s: Stroke = {}): void { const q = p.map((v) => this.cam.project(v)); this.poly(q.map((v) => [v.x, v.y]), s); }
  later(at: V3, draw: () => void): void { this.queue.push({ z: this.cam.project(at).z, draw }); }
  flush(): void { this.queue.sort((a, b) => b.z - a.z).forEach((i) => i.draw()); this.queue = []; }
  capsule(a: V3, b: V3, r: number, s: Stroke = {}): void {
    const mid: V3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    this.later(mid, () => {
      const p = this.cam.project(a), q = this.cam.project(b), ra = r * p.k, rb = r * q.k, d = Math.hypot(q.x - p.x, q.y - p.y);
      const st = { fill: PAPER, width: 1.6, ...s };
      if (d < Math.abs(ra - rb) + 0.5) { this.circle(ra > rb ? p.x : q.x, ra > rb ? p.y : q.y, Math.max(ra, rb), st); return; }
      const al = Math.atan2(q.y - p.y, q.x - p.x), be = Math.acos(Math.max(-1, Math.min(1, (ra - rb) / d))), pts: number[][] = [];
      for (let i = 0; i <= 12; i++) { const t = al + be + (i / 12) * (2 * Math.PI - 2 * be); pts.push([p.x + ra * Math.cos(t), p.y + ra * Math.sin(t)]); }
      for (let i = 0; i <= 12; i++) { const t = al - be + (i / 12) * 2 * be; pts.push([q.x + rb * Math.cos(t), q.y + rb * Math.sin(t)]); }
      this.poly(pts, { ...st, close: true });
    });
  }
  sphere(a: V3, r: number, s: Stroke = {}): void { this.later(a, () => { const p = this.cam.project(a); this.circle(p.x, p.y, r * p.k, { fill: PAPER, width: 1.6, ...s }); }); }
  box(T: Pose, h: V3, s: Stroke = {}): void {
    this.later(T.p, () => {
      const eye = this.cam.eye;
      for (let ax = 0; ax < 3; ax++) for (const sg of [1, -1]) {
        const n: V3 = [0, 0, 0];
        n[ax] = sg;
        const c: V3 = [0, 0, 0];
        c[ax] = sg * h[ax];
        const wc = papply(T, c), wn = sub3(papply(T, n), T.p);
        if (wn[0] * (eye[0] - wc[0]) + wn[1] * (eye[1] - wc[1]) + wn[2] * (eye[2] - wc[2]) <= 0) continue;
        const u = (ax + 1) % 3, v = (ax + 2) % 3, pts = [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => { const k: V3 = [0, 0, 0]; k[ax] = sg * h[ax]; k[u] = a * h[u]; k[v] = b * h[v]; const q = this.cam.project(papply(T, k)); return [q.x, q.y]; });
        this.poly(pts, { fill: ax === 2 ? PAPER : ax === 0 ? WASH : PAPER, width: 1.4, ...s, close: true });
      }
    });
  }
  cylinder(T: Pose, radius: number, half: number, s: Stroke = {}): void {
    this.later(T.p, () => {
      const ring = (z: number): number[][] => Array.from({ length: 28 }, (_, i) => { const a = (2 * Math.PI * i) / 28, p = this.cam.project(papply(T, [radius * Math.cos(a), radius * Math.sin(a), z])); return [p.x, p.y]; });
      const lo = ring(-half), hi = ring(half), topSeen = this.cam.eye[2] > T.p[2];
      this.poly(hull2([...lo, ...hi]), { fill: PAPER, width: 1.6, ...s, close: true });
      this.poly(topSeen ? hi : lo, { width: 1.2, ...s, fill: undefined, close: true });
    });
  }
  convex(shape: Convex, T: Pose, s: Stroke = {}): void {
    if (shape.kind === 'point') this.sphere(T.p, shape.r, s);
    else if (shape.kind === 'segment') this.capsule(papply(T, [0, 0, -shape.half]), papply(T, [0, 0, shape.half]), shape.r, s);
    else if (shape.kind === 'box') this.box(T, shape.h, s);
    else if (shape.kind === 'cylinder') this.cylinder(T, shape.radius, shape.half, s);
  }
  /** Floor grid with a heavier frame. */
  floor(n: number, step: number, cx = 0, cy = 0): void {
    for (let i = -n; i <= n; i++) {
      const edge = Math.abs(i) === n;
      this.line3([[cx + i * step, cy - n * step, 0], [cx + i * step, cy + n * step, 0]], { color: edge ? FAINT : PALE, width: edge ? 1.2 : 0.8 });
      this.line3([[cx - n * step, cy + i * step, 0], [cx + n * step, cy + i * step, 0]], { color: edge ? FAINT : PALE, width: edge ? 1.2 : 0.8 });
    }
  }
}

export function hull2(p: number[][]): number[][] {
  const s = [...p].sort((a, b) => a[0] - b[0] || a[1] - b[1]), half = (q: number[][]): number[][] => {
    const o: number[][] = [];
    for (const x of q) { while (o.length > 1 && (o[o.length - 1][0] - o[o.length - 2][0]) * (x[1] - o[o.length - 2][1]) - (o[o.length - 1][1] - o[o.length - 2][1]) * (x[0] - o[o.length - 2][0]) <= 0) o.pop(); o.push(x); }
    o.pop();
    return o;
  };
  return [...half(s), ...half(s.reverse())];
}
