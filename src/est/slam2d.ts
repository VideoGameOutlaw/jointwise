/** Planar lidar SLAM: simulated scanner, point-to-line scan matching, loop closure, pose-graph smoothing. */
import { Mat, cholesky, cholSolve } from '../math/linalg.ts';
import { type P2, apply2, between2, mul2, wrap } from '../math/lie.ts';
import type { Rng } from '../math/rng.ts';
import { Graph, between, prior, sqrtInfo } from './graph.ts';
import { se2 } from './filters.ts';

export type Seg = [number, number, number, number];
export type Scan = [number, number][];

export function raycast(walls: Seg[], x: number, y: number, th: number, max: number): number {
  const dx = Math.cos(th), dy = Math.sin(th);
  let best = max;
  for (const [ax, ay, bx, by] of walls) {
    const ex = bx - ax, ey = by - ay, den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-12) continue;
    const t = ((ax - x) * ey - (ay - y) * ex) / den, u = ((ax - x) * dy - (ay - y) * dx) / den;
    if (t > 1e-9 && t < best && u >= 0 && u <= 1) best = t;
  }
  return best;
}
/** Points in the sensor frame; beams that return nothing are dropped. */
export function scan(walls: Seg[], p: P2, o: { beams?: number; range?: number; noise?: number; rng?: Rng } = {}): Scan {
  const n = o.beams ?? 180, max = o.range ?? 8, out: Scan = [];
  for (let i = 0; i < n; i++) {
    const a = (2 * Math.PI * i) / n, r = raycast(walls, p[0], p[1], p[2] + a, max);
    if (r >= max) continue;
    const z = r + (o.rng && o.noise ? o.noise * o.rng.normal() : 0);
    out.push([z * Math.cos(a), z * Math.sin(a)]);
  }
  return out;
}

/** Uniform grid for nearest-point queries. */
class Buckets {
  private readonly m = new Map<number, number[]>();
  private readonly cell: number;
  private readonly pts: Scan;
  constructor(pts: Scan, cell: number) {
    this.pts = pts; this.cell = cell;
    pts.forEach((p, i) => { const k = this.key(Math.floor(p[0] / cell), Math.floor(p[1] / cell)), l = this.m.get(k); if (l) l.push(i); else this.m.set(k, [i]); });
  }
  private key(x: number, y: number): number { return (x + 5000) * 10007 + (y + 5000); }
  nearest(x: number, y: number): { i: number; d: number } {
    const cx = Math.floor(x / this.cell), cy = Math.floor(y / this.cell);
    let i = -1, d = this.cell * this.cell;
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const k of this.m.get(this.key(cx + a, cy + b)) ?? []) { const e = (this.pts[k][0] - x) ** 2 + (this.pts[k][1] - y) ** 2; if (e < d) { d = e; i = k; } }
    return { i, d: Math.sqrt(d) };
  }
}
/** Line normals fitted to each point's two neighbours on either side. Null where the neighbourhood is not a line. */
function normals(s: Scan): ([number, number] | null)[] {
  const n = s.length;
  return s.map((p, i) => {
    const nb = [i - 2, i - 1, i, i + 1, i + 2].map((k) => s[(k + n) % n]).filter((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.8);
    if (nb.length < 3) return null;
    const mx = nb.reduce((a, q) => a + q[0], 0) / nb.length, my = nb.reduce((a, q) => a + q[1], 0) / nb.length;
    let a = 0, b = 0, c = 0;
    for (const q of nb) { a += (q[0] - mx) ** 2; b += (q[0] - mx) * (q[1] - my); c += (q[1] - my) ** 2; }
    const th = 0.5 * Math.atan2(2 * b, a - c), small = (a + c) / 2 - Math.hypot((a - c) / 2, b), large = a + c - small;
    return small > 0.05 * large ? null : [-Math.sin(th), Math.cos(th)];
  });
}
export interface MatchResult { pose: P2; rmse: number; inliers: number; cov: Mat; iterations: number }
/** Point-to-line ICP: pose of scan b in the frame of scan a. */
export function match(a: Scan, b: Scan, guess: P2, o: { reach?: number; iterations?: number } = {}): MatchResult {
  let x: P2 = [...guess], rmse = Infinity, inliers = 0, H = new Mat(3, 3), it = 0;
  const reach = o.reach ?? 0.6, idx = new Buckets(a, reach), nrm = normals(a);
  for (; it < (o.iterations ?? 40); it++) {
    const c = Math.cos(x[2]), s = Math.sin(x[2]), g = new Float64Array(3), gate = Math.max(0.12, reach * 0.8 ** it);
    let sum = 0, n = 0;
    H = new Mat(3, 3);
    for (const [px, py] of b) {
      const wx = x[0] + c * px - s * py, wy = x[1] + s * px + c * py, k = idx.nearest(wx, wy);
      if (k.i < 0 || k.d > gate) continue;
      const nv = nrm[k.i];
      if (!nv) continue;
      const r = nv[0] * (wx - a[k.i][0]) + nv[1] * (wy - a[k.i][1]), J = [nv[0] * c + nv[1] * s, -nv[0] * s + nv[1] * c, nv[0] * (-s * px - c * py) + nv[1] * (c * px - s * py)];
      for (let i = 0; i < 3; i++) { g[i] += J[i] * r; for (let j = 0; j < 3; j++) H.add(i, j, J[i] * J[j]); }
      sum += r * r; n++;
    }
    inliers = n / Math.max(1, b.length);
    if (n < 10) return { pose: x, rmse: Infinity, inliers: 0, cov: Mat.eye(3, 1e3), iterations: it };
    rmse = Math.sqrt(sum / n);
    for (let i = 0; i < 3; i++) H.add(i, i, 1e-4);
    const L = cholesky(H);
    if (!L) break;
    const d = cholSolve(L, g.map((v) => -v));
    x = mul2(x, [d[0], d[1], d[2]]);
    if (Math.hypot(...d) < 1e-7 && it > 8) break;
  }
  const s2 = Math.max(rmse * rmse, 1e-5), L = cholesky(H), cov = new Mat(3, 3);
  if (L) for (let j = 0; j < 3; j++) { const e = new Float64Array(3); e[j] = 1; const col = cholSolve(L, e); for (let i = 0; i < 3; i++) cov.set(i, j, col[i] * s2); }
  for (let i = 0; i < 3; i++) cov.add(i, i, 1e-6);
  return { pose: x, rmse, inliers, cov, iterations: it };
}

export interface Keyframe { id: number; scan: Scan; odom: P2; truth: P2 }
export interface LoopEdge { a: number; b: number }

/** Incremental front end with an optimised back end. `closeLoops: false` leaves pure scan-matched dead reckoning. */
export class Slam2D {
  readonly graph = new Graph();
  readonly frames: Keyframe[] = [];
  readonly loops: LoopEdge[] = [];
  readonly opt: { closeLoops: boolean; matchOdometry: boolean; loopRadius: number; minGap: number; loopEvery: number };
  lastOptimize: { before: number; after: number } | null = null;
  constructor(o: Partial<Slam2D['opt']> = {}) { this.opt = { closeLoops: true, matchOdometry: true, loopRadius: 2.5, minGap: 15, loopEvery: 3, ...o }; }
  get poses(): P2[] { return this.graph.values as P2[]; }
  /** Adds a keyframe from an odometry increment and a scan. Returns true when a loop was closed. */
  add(odomDelta: P2, sc: Scan, truth: P2, odomCov: Mat): boolean {
    const id = this.frames.length;
    if (id === 0) {
      this.graph.addVariable(se2, [...truth] as P2);
      this.graph.add(prior(0, se2, [...truth] as P2, Mat.eye(3, 1e3)));
      this.frames.push({ id, scan: sc, odom: truth, truth });
      return false;
    }
    const prev = this.frames[id - 1];
    let rel = odomDelta, cov = odomCov;
    if (this.opt.matchOdometry) { const m = match(prev.scan, sc, odomDelta); if (m.inliers > 0.5 && m.rmse < 0.1) { rel = m.pose; cov = m.cov.scale(4); } }
    this.graph.addVariable(se2, mul2(this.poses[id - 1], rel));
    this.graph.add(between(id - 1, id, rel, sqrtInfo(cov)));
    this.frames.push({ id, scan: sc, odom: mul2(prev.odom, odomDelta), truth });
    const last = this.loops.length ? this.loops[this.loops.length - 1].b : -Infinity;
    return this.opt.closeLoops && id - last >= this.opt.loopEvery && this.tryClose(id);
  }
  private tryClose(id: number): boolean {
    const me = this.poses[id];
    let best: { k: number; m: MatchResult } | null = null;
    const cand: { k: number; d: number }[] = [];
    for (let k = 0; k < id - this.opt.minGap; k++) { const d = Math.hypot(this.poses[k][0] - me[0], this.poses[k][1] - me[1]); if (d < this.opt.loopRadius) cand.push({ k, d }); }
    for (const { k } of cand.sort((a, b) => a.d - b.d).slice(0, 4)) {
      const g = between2(this.poses[k], me);
      for (const t of [0, 0.15, -0.15]) {
        const m = match(this.frames[k].scan, this.frames[id].scan, [g[0], g[1], wrap(g[2] + t)], { reach: 1.2 });
        if (m.inliers > 0.75 && m.rmse < 0.05 && (!best || m.rmse / m.inliers < best.m.rmse / best.m.inliers)) best = { k, m };
      }
    }
    if (!best) return false;
    this.graph.add(between(best.k, id, best.m.pose, sqrtInfo(best.m.cov.scale(4))));
    this.loops.push({ a: best.k, b: id });
    const before = this.graph.cost(), r = this.graph.optimize({ maxIter: 12 });
    this.lastOptimize = { before, after: r.cost };
    return true;
  }
  /** Root-mean-square position error against truth. */
  error(): number { let s = 0; this.frames.forEach((f, i) => { s += (this.poses[i][0] - f.truth[0]) ** 2 + (this.poses[i][1] - f.truth[1]) ** 2; }); return Math.sqrt(s / Math.max(1, this.frames.length)); }
  odomError(): number { let s = 0; for (const f of this.frames) s += (f.odom[0] - f.truth[0]) ** 2 + (f.odom[1] - f.truth[1]) ** 2; return Math.sqrt(s / Math.max(1, this.frames.length)); }
  map(): [number, number][] { return this.frames.flatMap((f, i) => f.scan.map((p) => apply2(this.poses[i], p[0], p[1]))); }
}

/** A small floor plan with a loop corridor, and a drive around it. */
export function floorPlan(): Seg[] {
  const rect = (x0: number, y0: number, x1: number, y1: number): Seg[] => [[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0]];
  return [...rect(0, 0, 16, 11), ...rect(3.2, 3, 7, 8), ...rect(8.6, 3, 13, 5), ...rect(8.6, 6.4, 13, 8), ...rect(0, 5, 0.8, 6.2), ...rect(15.1, 2, 16, 3.4), ...rect(6, 0, 7.2, 0.7), ...rect(10, 10.2, 11.4, 11), ...rect(2, 10.3, 3, 11)];
}
export function driveLoop(laps = 2, step = 0.45): P2[] {
  const way: [number, number][] = [[1.7, 1.6], [14.2, 1.6], [14.2, 9.4], [1.9, 9.4]], out: P2[] = [];
  let x = way[0][0], y = way[0][1], th = 0;
  for (let l = 0; l < laps; l++) for (let k = 1; k <= 4; k++) {
    const t = way[k % 4];
    for (let g = 0; g < 400 && Math.hypot(t[0] - x, t[1] - y) > step * 1.2; g++) {
      const want = Math.atan2(t[1] - y, t[0] - x), d = wrap(want - th), turn = Math.max(-0.35, Math.min(0.35, d)), go = Math.abs(d) > 0.8 ? 0.4 : 1;
      th = wrap(th + turn); x += step * go * Math.cos(th); y += step * go * Math.sin(th);
      out.push([x, y, th]);
    }
  }
  return out;
}
/** Noisy odometry increments along a true path, with a systematic heading bias. */
export function odometry(path: P2[], rng: Rng, o: { bias?: number; sd?: [number, number, number] } = {}): P2[] {
  const sd = o.sd ?? [0.02, 0.01, 0.008];
  return path.slice(1).map((p, i) => { const d = between2(path[i], p); return [d[0] + sd[0] * rng.normal(), d[1] + sd[1] * rng.normal(), d[2] + (o.bias ?? 0.003) + sd[2] * rng.normal()]; });
}
