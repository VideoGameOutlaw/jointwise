/**
 * Certified collision checking along polynomial joint trajectories. Joint speed over any sub-interval is bounded by
 * Bernstein coefficients of the derivative, and the link motion bound turns that into a distance, so a "free" answer
 * covers every instant rather than samples.
 */
import type { Scene } from '../plan/scene.ts';
import { drain, type Steps } from '../plan/sampling.ts';
import { Spline } from '../plan/toppra.ts';

export interface Piece { coef: number[][]; T: number }
export interface Certificate { ok: boolean; checks: number; minClearance: number; failAt?: { piece: number; t: number } }

const binom = (n: number, k: number): number => { let r = 1; for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1); return r; };
/** Upper bound of |p'(t)| on [a, b] for p with coefficients c (lowest first). */
export function speedBound(c: ArrayLike<number>, a: number, b: number): number {
  const d: number[] = [];
  for (let i = 1; i < c.length; i++) d.push(i * c[i]);
  if (!d.length) return 0;
  // coefficients in x where t = a + (b-a) x
  const n = d.length - 1, w = b - a, e: number[] = [];
  for (let k = 0; k <= n; k++) { let s = 0; for (let i = k; i <= n; i++) s += d[i] * binom(i, k) * a ** (i - k); e.push(s * w ** k); }
  let m = 0;
  for (let j = 0; j <= n; j++) { let s = 0; for (let k = 0; k <= j; k++) s += (binom(j, k) / binom(n, k)) * e[k]; m = Math.max(m, Math.abs(s)); }
  return m;
}
export const evalPoly = (c: ArrayLike<number>, t: number): number => { let s = 0; for (let i = c.length - 1; i >= 0; i--) s = s * t + c[i]; return s; };

export interface CertifyOptions { margin?: number; minInterval?: number }
export const certify = (scene: Scene, pieces: Piece[], o: CertifyOptions = {}): Certificate => drain(certifyTask(scene, pieces, o));
function* certifyTask(scene: Scene, pieces: Piece[], o: CertifyOptions): Steps<Certificate> {
  const margin = o.margin ?? 0, floor = o.minInterval ?? 1e-5;
  let checks = 0, minClearance = Infinity;
  for (let p = 0; p < pieces.length; p++) {
    const { coef, T } = pieces[p], stack: [number, number][] = [[0, T]];
    while (stack.length) {
      yield;
      const [a, b] = stack.pop() as [number, number], mid = (a + b) / 2;
      const c = scene.clearance(coef.map((k) => evalPoly(k, mid)));
      checks++;
      minClearance = Math.min(minClearance, c);
      if (c <= margin) return { ok: false, checks, minClearance, failAt: { piece: p, t: mid } };
      const half = (b - a) / 2, dq = coef.map((k) => speedBound(k, a, b) * half);
      if (scene.worstBound(dq) < c - margin) continue;
      if (b - a < floor * T) return { ok: false, checks, minClearance, failAt: { piece: p, t: mid } };
      stack.push([mid, b], [a, mid]);
    }
  }
  return { ok: true, checks, minClearance };
}

/**
 * A spline that follows a certified polyline closely enough to be certified itself. Way-points are densified until the
 * certificate holds; `ok` is false when even the finest spacing fails.
 */
export const certifiedSpline = (scene: Scene, path: number[][], margin = 0): { spline: Spline; certificate: Certificate } => drain(certifiedSplineTask(scene, path, margin));
export function* certifiedSplineTask(scene: Scene, path: number[][], margin = 0): Steps<{ spline: Spline; certificate: Certificate }> {
  let spline = new Spline(path), certificate = yield* certifyTask(scene, spline.pieces(), { margin });
  for (const cut of [0.8, 0.35, 0.15, 0.06, 0.02]) {
    if (certificate.ok) break;
    const dense: number[][] = [path[0]];
    for (let i = 1; i < path.length; i++) {
      const n = Math.max(1, Math.ceil(Math.hypot(...path[i].map((x, k) => x - path[i - 1][k])) / cut));
      for (let k = 1; k <= n; k++) dense.push(path[i].map((x, d) => path[i - 1][d] + (k / n) * (x - path[i - 1][d])));
    }
    spline = new Spline(dense);
    certificate = yield* certifyTask(scene, spline.pieces(), { margin });
  }
  return { spline, certificate };
}
