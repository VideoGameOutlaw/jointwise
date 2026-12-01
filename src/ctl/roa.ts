/** Regions of attraction for LQR: sampled estimates, and an interval-arithmetic certificate for planar systems. */
import { Mat, cholesky, dot } from '../math/linalg.ts';
import type { Rng } from '../math/rng.ts';

/** Closed interval with outward rounding by a relative ulp. */
export type Iv = readonly [number, number];
const out = (lo: number, hi: number): Iv => [lo - Math.abs(lo) * 2.3e-16 - 5e-324, hi + Math.abs(hi) * 2.3e-16 + 5e-324];
export const iv = (a: number, b = a): Iv => [a, b];
export const iadd = (a: Iv, b: Iv): Iv => out(a[0] + b[0], a[1] + b[1]);
export const imul = (a: Iv, b: Iv): Iv => { const p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]; return out(Math.min(...p), Math.max(...p)); };
export const isq = (a: Iv): Iv => { const x = a[0] * a[0], y = a[1] * a[1]; return out(a[0] <= 0 && a[1] >= 0 ? 0 : Math.min(x, y), Math.max(x, y)); };
export const iclamp = (a: Iv, l: number): Iv => [Math.max(-l, Math.min(l, a[0])), Math.max(-l, Math.min(l, a[1]))];
export function isin(a: Iv): Iv {
  if (a[1] - a[0] >= 2 * Math.PI) return [-1, 1];
  let lo = Math.min(Math.sin(a[0]), Math.sin(a[1])), hi = Math.max(Math.sin(a[0]), Math.sin(a[1]));
  const has = (c: number): boolean => Math.ceil((a[0] - c) / (2 * Math.PI)) * 2 * Math.PI + c <= a[1];
  if (has(Math.PI / 2)) hi = 1;
  if (has(-Math.PI / 2)) lo = -1;
  return [Math.max(-1, lo - 1e-15), Math.min(1, hi + 1e-15)];
}

/** Largest level found by bisection such that V̇ < 0 at every sample on the ellipsoid shells below it. A sampled estimate, not a proof. */
export function sampledLevel(P: Mat, f: (x: Float64Array) => ArrayLike<number>, rng: Rng, o: { samples?: number; max?: number } = {}): number {
  const n = P.r, L = cholesky(P), N = o.samples ?? 4000;
  if (!L) throw new Error('P must be positive definite');
  // x = L^{-T} z √ρ lies on V = ρ for unit z
  const back = (z: ArrayLike<number>): Float64Array => { const x = Float64Array.from(z); for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= L.at(k, i) * x[k]; x[i] /= L.at(i, i); } return x; };
  let best = o.max ?? 1e3;
  for (let s = 0; s < N; s++) {
    const g = rng.gauss(n), l = Math.hypot(...g), d = back(g.map((v) => v / l)), bad = (r: number): boolean => { const x = d.map((v) => v * Math.sqrt(r)); return 2 * dot(P.mulv(x), f(x)) >= 0; };
    for (let k = 1; k <= 24; k++) { const r = best * (k / 24) ** 2; if (bad(r)) { let a = best * ((k - 1) / 24) ** 2, b = r; for (let j = 0; j < 30; j++) { const m = (a + b) / 2; if (bad(m)) b = m; else a = m; } best = a; break; } }
  }
  return best;
}

export interface RoaCertificate { ok: boolean; boxes: number; inner: number; outer: number; counterexample?: [number, number] }
/**
 * Proves V̇ < 0 for every point of a planar system with inner <= V <= outer by branch and bound in interval arithmetic.
 * A true answer means every trajectory starting below `outer` enters V <= inner.
 */
export function certifyPlanar(P: Mat, f: (x: Iv, y: Iv) => [Iv, Iv], inner: number, outer: number, maxBoxes = 400000): RoaCertificate {
  const det = P.at(0, 0) * P.at(1, 1) - P.at(0, 1) ** 2, rx = Math.sqrt((outer * P.at(1, 1)) / det) * 1.0001, ry = Math.sqrt((outer * P.at(0, 0)) / det) * 1.0001;
  const stack: [Iv, Iv][] = [[[-rx, rx], [-ry, ry]]], p = [iv(P.at(0, 0)), iv(P.at(0, 1)), iv(P.at(1, 1))];
  let boxes = 0;
  while (stack.length) {
    const [x, y] = stack.pop() as [Iv, Iv];
    if (++boxes > maxBoxes) return { ok: false, boxes, inner, outer };
    const V = iadd(iadd(imul(p[0], isq(x)), imul(imul(iv(2), p[1]), imul(x, y))), imul(p[2], isq(y)));
    if (V[0] > outer || V[1] < inner) continue;
    const gx = imul(iv(2), iadd(imul(p[0], x), imul(p[1], y))), gy = imul(iv(2), iadd(imul(p[1], x), imul(p[2], y))), [fx, fy] = f(x, y);
    if (iadd(imul(gx, fx), imul(gy, fy))[1] < 0) continue;
    const mx = (x[0] + x[1]) / 2, my = (y[0] + y[1]) / 2;
    if (Math.max(x[1] - x[0], y[1] - y[0]) < 1e-7) return { ok: false, boxes, inner, outer, counterexample: [mx, my] };
    if ((x[1] - x[0]) / rx >= (y[1] - y[0]) / ry) stack.push([[x[0], mx], y], [[mx, x[1]], y]);
    else stack.push([x, [y[0], my]], [x, [my, y[1]]]);
  }
  return { ok: true, boxes, inner, outer };
}
