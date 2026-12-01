/** Minimum-snap polynomial trajectories and the quadrotor's differentially flat map. */
import { Mat, LU } from '../math/linalg.ts';
import { type V3, add3, cross, dot3, mul3, norm3, unit3 } from '../math/lie.ts';
import type { Piece } from './certify.ts';

const DEG = 7, NC = DEG + 1;
const fall = (n: number, d: number): number => { let r = 1; for (let i = 0; i < d; i++) r *= n - i; return r; };
export function deriv(c: ArrayLike<number>, t: number, d: number): number {
  let s = 0;
  for (let i = c.length - 1; i >= d; i--) s = s * t + c[i] * fall(i, d);
  return s;
}
/** Snap cost matrix of one seventh-order segment. */
export function snapCost(T: number): Mat {
  const Q = new Mat(NC, NC);
  for (let i = 4; i < NC; i++) for (let j = 4; j < NC; j++) Q.set(i, j, (fall(i, 4) * fall(j, 4) * T ** (i + j - 7)) / (i + j - 7));
  return Q;
}
/** One axis: rest-to-rest through the waypoints, continuous to the fourth derivative. Solved as one KKT system. */
export function minSnapAxis(w: number[], times: number[]): number[][] {
  const S = times.length, n = S * NC, rows: Float64Array[] = [], rhs: number[] = [];
  const row = (): Float64Array => new Float64Array(n), basis = (r: Float64Array, seg: number, t: number, d: number, s: number): void => { for (let i = d; i < NC; i++) r[seg * NC + i] += s * fall(i, d) * t ** (i - d); };
  for (let k = 0; k < S; k++) {
    let r = row(); basis(r, k, 0, 0, 1); rows.push(r); rhs.push(w[k]);
    r = row(); basis(r, k, times[k], 0, 1); rows.push(r); rhs.push(w[k + 1]);
    if (k) for (let d = 1; d <= 4; d++) { r = row(); basis(r, k - 1, times[k - 1], d, 1); basis(r, k, 0, d, -1); rows.push(r); rhs.push(0); }
  }
  for (let d = 1; d <= 3; d++) { let r = row(); basis(r, 0, 0, d, 1); rows.push(r); rhs.push(0); r = row(); basis(r, S - 1, times[S - 1], d, 1); rows.push(r); rhs.push(0); }
  const m = rows.length, K = new Mat(n + m, n + m), b = new Float64Array(n + m);
  times.forEach((T, k) => K.setBlock(k * NC, k * NC, snapCost(T)));
  rows.forEach((r, i) => { for (let j = 0; j < n; j++) { K.set(n + i, j, r[j]); K.set(j, n + i, r[j]); } b[n + i] = rhs[i]; });
  const x = new LU(K).solve(b);
  return times.map((_, k) => Array.from(x.subarray(k * NC, (k + 1) * NC)));
}
export function minSnap(points: number[][], times: number[]): Piece[] {
  if (points.length !== times.length + 1 || times.some((t) => !(t > 0))) throw new Error('need one positive duration per segment');
  const axes = points[0].map((_, d) => minSnapAxis(points.map((p) => p[d]), times));
  return times.map((T, k) => ({ T, coef: axes.map((a) => a[k]) }));
}
export const snapOf = (pieces: Piece[]): number => pieces.reduce((s, p) => { const Q = snapCost(p.T); return s + p.coef.reduce((a, c) => { const q = Q.mulv(c); return a + c.reduce((z, v, i) => z + v * q[i], 0); }, 0); }, 0);

/** Duration allocation by projected gradient on log-times at fixed total time. */
export function allocateTimes(points: number[][], total: number, iters = 60): number[] {
  const n = points.length - 1, len = Array.from({ length: n }, (_, i) => Math.max(1e-6, Math.hypot(...points[i].map((x, d) => points[i + 1][d] - x))));
  const norm = (t: number[]): number[] => { const s = t.reduce((a, b) => a + b, 0); return t.map((x) => (x * total) / s); };
  let t = norm(len.map(Math.sqrt)), c = snapOf(minSnap(points, t)), step = 0.3;
  for (let k = 0; k < iters && step > 1e-4; k++) {
    const g = t.map((_, i) => { const p = norm(t.map((x, j) => (j === i ? x * 1.001 : x))); return (snapOf(minSnap(points, p)) - c) / 0.001 / c; });
    const gm = Math.max(...g.map(Math.abs), 1e-12), cand = norm(t.map((x, i) => x * Math.exp((-step * g[i]) / gm))), cc = snapOf(minSnap(points, cand));
    if (cc < c) { t = cand; c = cc; step *= 1.2; } else step *= 0.5;
  }
  return t;
}

export interface FlatState { R: number[]; thrust: number; omega: V3; torque: V3; p: V3; v: V3 }
/** Attitude, rates, thrust and torque from a flat output trajectory [x, y, z, yaw]. Rates and torque are exact up to finite differences of the attitude. */
export function quadrotorFlat(pieces: Piece[], t: number, mass: number, J: V3, g = 9.81): FlatState {
  const at = (s: number): { p: V3; v: V3; a: V3; yaw: number } => {
    let k = 0, x = Math.max(0, s);
    while (k < pieces.length - 1 && x > pieces[k].T) x -= pieces[k++].T;
    const c = pieces[k].coef, d = (n: number): V3 => [deriv(c[0], x, n), deriv(c[1], x, n), deriv(c[2], x, n)];
    return { p: d(0), v: d(1), a: d(2), yaw: c[3] ? deriv(c[3], x, 0) : 0 };
  };
  const att = (s: number): { R: number[]; f: number } => {
    const { a, yaw } = at(s), f = mul3(add3(a, [0, 0, g]), mass), n = norm3(f);
    if (n < 1e-9) throw new Error('free fall: the flat map is singular');
    const z = mul3(f, 1 / n), y = unit3(cross(z, [Math.cos(yaw), Math.sin(yaw), 0])), x = cross(y, z);
    return { R: [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]], f: n };
  };
  const rate = (s: number): V3 => {
    const h = 1e-4, a = att(s - h).R, b = att(s + h).R, R = att(s).R, W = Array.from({ length: 9 }, (_, i) => (b[i] - a[i]) / (2 * h));
    // vee(RᵀṘ)
    const col = (m: number[], j: number): V3 => [m[j], m[j + 3], m[j + 6]];
    return [dot3(col(R, 2), col(W, 1)), dot3(col(R, 0), col(W, 2)), dot3(col(R, 1), col(W, 0))];
  };
  const h = 1e-3, w = rate(t), wa = rate(t - h), wb = rate(t + h), wd = mul3([wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2]], 1 / (2 * h));
  const Jw: V3 = [J[0] * w[0], J[1] * w[1], J[2] * w[2]], tau = add3([J[0] * wd[0], J[1] * wd[1], J[2] * wd[2]], cross(w, Jw));
  const { R, f } = att(t), s = at(t);
  return { R, thrust: f, omega: w, torque: tau, p: s.p, v: s.v };
}
/** Rotor thrusts for a plus-layout quadrotor. Negative values mean the trajectory is infeasible. */
export function mixer(thrust: number, tau: V3, arm: number, drag: number): number[] {
  const a = thrust / 4, b = tau[0] / (2 * arm), c = tau[1] / (2 * arm), d = tau[2] / (4 * drag);
  return [a - c - d, a + b + d, a + c - d, a - b + d];
}
