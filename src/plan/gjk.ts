/** Convex shapes, GJK distance, EPA penetration, and conservative-advancement continuous collision. */
import { type Pose, type V3, add3, cross, dot3, expSO3, mul3, norm3, papply, rmul, rotT, sub3 } from '../math/lie.ts';

/** A convex core swept by a sphere of radius `r`. Spheres and capsules keep point and segment cores, so they are exact. */
export type Convex =
  | { kind: 'point'; r: number }
  | { kind: 'segment'; half: number; r: number }
  | { kind: 'box'; h: V3; r: number }
  | { kind: 'cylinder'; radius: number; half: number; r: number }
  | { kind: 'hull'; pts: V3[]; r: number };

export function support(s: Convex, T: Pose, d: V3): V3 {
  const l = rotT(T.R, d);
  let p: V3;
  switch (s.kind) {
    case 'point': p = [0, 0, 0]; break;
    case 'segment': p = [0, 0, l[2] >= 0 ? s.half : -s.half]; break;
    case 'box': p = [l[0] >= 0 ? s.h[0] : -s.h[0], l[1] >= 0 ? s.h[1] : -s.h[1], l[2] >= 0 ? s.h[2] : -s.h[2]]; break;
    case 'cylinder': {
      const n = Math.hypot(l[0], l[1]);
      p = [n > 1e-12 ? (s.radius * l[0]) / n : 0, n > 1e-12 ? (s.radius * l[1]) / n : 0, l[2] >= 0 ? s.half : -s.half];
      break;
    }
    case 'hull': {
      let best = -Infinity;
      p = s.pts[0];
      for (const x of s.pts) { const v = dot3(x, l); if (v > best) { best = v; p = x; } }
    }
  }
  return papply(T, p);
}
/** Radius of the smallest origin-centred ball containing the shape. */
export function radiusOf(s: Convex): number {
  switch (s.kind) {
    case 'point': return s.r;
    case 'segment': return s.half + s.r;
    case 'box': return norm3(s.h) + s.r;
    case 'cylinder': return Math.hypot(s.radius, s.half) + s.r;
    case 'hull': return Math.max(...s.pts.map(norm3)) + s.r;
  }
}
export interface Box3 { lo: V3; hi: V3 }
export function aabb(s: Convex, T: Pose): Box3 {
  const lo: V3 = [0, 0, 0], hi: V3 = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const d: V3 = [0, 0, 0];
    d[k] = 1; hi[k] = support(s, T, d)[k] + s.r;
    d[k] = -1; lo[k] = support(s, T, d)[k] - s.r;
  }
  return { lo, hi };
}

interface Vtx { w: V3; a: V3; b: V3 }
/** Closest point to the origin on the hull of up to four points, by testing every face of the simplex. */
function closest(sx: Vtx[]): { v: V3; keep: Vtx[]; lam: number[] } {
  let best: { v: V3; keep: Vtx[]; lam: number[] } | null = null, bd = Infinity;
  const n = sx.length;
  for (let mask = 1; mask < 1 << n; mask++) {
    const s = sx.filter((_, i) => mask & (1 << i)), l = bary(s);
    if (!l || l.some((x) => x < 0)) continue;
    const v: V3 = [0, 0, 0];
    s.forEach((p, i) => { for (let k = 0; k < 3; k++) v[k] += l[i] * p.w[k]; });
    const d = dot3(v, v);
    if (d < bd - 1e-18 || (d <= bd && best && s.length < best.keep.length)) { bd = d; best = { v, keep: s, lam: l }; }
  }
  return best ?? { v: sx[0].w, keep: [sx[0]], lam: [1] };
}
/** Barycentric coordinates of the projection of the origin on the affine hull. */
function bary(s: Vtx[]): number[] | null {
  if (s.length === 1) return [1];
  const e = s.slice(1).map((p) => sub3(p.w, s[0].w)), b = e.map((x) => -dot3(x, s[0].w));
  if (e.length === 1) {
    const d = dot3(e[0], e[0]);
    if (d < 1e-24) return null;
    const t = b[0] / d;
    return [1 - t, t];
  }
  if (e.length === 2) {
    const a = dot3(e[0], e[0]), c = dot3(e[0], e[1]), d = dot3(e[1], e[1]), det = a * d - c * c;
    if (det < 1e-14 * a * d + 1e-30) return null;
    const u = (b[0] * d - b[1] * c) / det, v = (a * b[1] - c * b[0]) / det;
    return [1 - u - v, u, v];
  }
  const N = cross(e[1], e[2]), det = dot3(e[0], N), sc = norm3(e[0]) * norm3(e[1]) * norm3(e[2]);
  if (Math.abs(det) < 1e-12 * sc + 1e-40) return null;
  const o = mul3(s[0].w, -1);
  const u = dot3(o, N) / det, v = dot3(o, cross(e[2], e[0])) / det, w = dot3(o, cross(e[0], e[1])) / det;
  return [1 - u - v - w, u, v, w];
}

export interface Proximity {
  /** Signed distance: negative means penetration depth. */
  d: number;
  /** Witness points on each surface and the unit normal pointing from B to A. */
  pa: V3; pb: V3; n: V3;
}

function minkowski(A: Convex, TA: Pose, B: Convex, TB: Pose, dir: V3): Vtx {
  const a = support(A, TA, dir), b = support(B, TB, mul3(dir, -1));
  return { w: sub3(a, b), a, b };
}

export function proximity(A: Convex, TA: Pose, B: Convex, TB: Pose): Proximity {
  let dir = sub3(TA.p, TB.p);
  if (dot3(dir, dir) < 1e-20) dir = [1, 0.3, 0.2];
  let sx: Vtx[] = [minkowski(A, TA, B, TB, mul3(dir, -1))], c = closest(sx);
  const scale = radiusOf(A) + radiusOf(B);
  for (let it = 0; it < 100; it++) {
    const d2 = dot3(c.v, c.v);
    if (d2 < 1e-20 * scale * scale || c.keep.length === 4) { c.v = [0, 0, 0]; break; }
    const w = minkowski(A, TA, B, TB, mul3(c.v, -1));
    if (d2 - dot3(c.v, w.w) <= 1e-12 * d2 + 1e-18 * scale * scale || c.keep.some((p) => dot3(sub3(p.w, w.w), sub3(p.w, w.w)) < 1e-24 * scale * scale)) break;
    sx = [...c.keep, w];
    const nx = closest(sx);
    if (dot3(nx.v, nx.v) >= d2) break;
    c = nx;
  }
  const L = norm3(c.v), r = A.r + B.r;
  if (L > 1e-10 * scale) {
    const n = mul3(c.v, 1 / L), pa: V3 = [0, 0, 0], pb: V3 = [0, 0, 0];
    c.keep.forEach((p, i) => { for (let k = 0; k < 3; k++) { pa[k] += c.lam[i] * p.a[k]; pb[k] += c.lam[i] * p.b[k]; } });
    return { d: L - r, pa: sub3(pa, mul3(n, A.r)), pb: add3(pb, mul3(n, B.r)), n };
  }
  return epa(A, TA, B, TB, c.keep, scale);
}

interface Face { v: [Vtx, Vtx, Vtx]; n: V3; d: number }
function makeFace(a: Vtx, b: Vtx, c: Vtx): Face | null {
  const n = cross(sub3(b.w, a.w), sub3(c.w, a.w)), l = norm3(n);
  if (l < 1e-18) return null;
  const u = mul3(n, 1 / l);
  return { v: [a, b, c], n: u, d: dot3(u, a.w) };
}
function epa(A: Convex, TA: Pose, B: Convex, TB: Pose, start: Vtx[], scale: number): Proximity {
  const r = A.r + B.r, eps = 1e-9 * scale, sx = [...start];
  const far = (d: V3): Vtx => minkowski(A, TA, B, TB, d);
  const flat = (n: V3, pa: V3, pb: V3): Proximity => ({ d: -r, pa: sub3(pa, mul3(n, A.r)), pb: add3(pb, mul3(n, B.r)), n });
  const axes: V3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]];
  if (sx.length < 2) for (const a of axes) { const w = far(a); if (norm3(sub3(w.w, sx[0].w)) > eps) { sx.push(w); break; } }
  if (sx.length < 2) return flat([0, 0, 1], sx[0].a, sx[0].b);
  if (sx.length < 3) {
    const e = sub3(sx[1].w, sx[0].w);
    for (const a of axes) {
      const d = cross(e, a);
      if (norm3(d) < 1e-9 * norm3(e)) continue;
      for (const s of [1, -1]) { const w = far(mul3(d, s)); if (norm3(cross(e, sub3(w.w, sx[0].w))) > eps * norm3(e)) { sx.push(w); break; } }
      if (sx.length === 3) break;
    }
    if (sx.length < 3) { const d = cross(e, Math.abs(e[0]) < Math.abs(e[1]) ? [1, 0, 0] : [0, 1, 0]); return flat(mul3(d, 1 / norm3(d)), sx[0].a, sx[0].b); }
  }
  const n0 = cross(sub3(sx[1].w, sx[0].w), sub3(sx[2].w, sx[0].w)), u0 = mul3(n0, 1 / norm3(n0));
  if (sx.length < 4) {
    const p = far(u0), q = far(mul3(u0, -1)), hp = dot3(u0, sub3(p.w, sx[0].w)), hq = -dot3(u0, sub3(q.w, sx[0].w));
    if (Math.max(hp, hq) < eps) { const l = bary(sx.slice(0, 3)) ?? [1, 0, 0]; const pt: V3 = [0, 0, 0]; sx.slice(0, 3).forEach((s, i) => { for (let k = 0; k < 3; k++) pt[k] += l[i] * s.a[k]; }); return flat(u0, pt, pt); }
    sx.push(hp >= hq ? p : q);
  }
  const cen: V3 = mul3(add3(add3(sx[0].w, sx[1].w), add3(sx[2].w, sx[3].w)), 0.25);
  const oriented = (a: Vtx, b: Vtx, c: Vtx): Face | null => { const f = makeFace(a, b, c); return f && dot3(f.n, sub3(a.w, cen)) < 0 ? makeFace(a, c, b) : f; };
  let faces = [oriented(sx[0], sx[1], sx[2]), oriented(sx[0], sx[1], sx[3]), oriented(sx[0], sx[2], sx[3]), oriented(sx[1], sx[2], sx[3])].filter((f): f is Face => f !== null);
  let best = faces[0];
  for (let it = 0; it < 300; it++) {
    best = faces[0];
    for (const f of faces) if (f.d < best.d) best = f;
    const w = far(best.n), h = dot3(w.w, best.n);
    if (h - best.d < 1e-10 * scale) break;
    const keep: Face[] = [], edges: [Vtx, Vtx][] = [];
    for (const f of faces) {
      if (dot3(f.n, sub3(w.w, f.v[0].w)) <= 1e-13 * scale) { keep.push(f); continue; }
      for (let i = 0; i < 3; i++) {
        const a = f.v[i], b = f.v[(i + 1) % 3], k = edges.findIndex((e) => e[0] === b && e[1] === a);
        if (k >= 0) edges.splice(k, 1); else edges.push([a, b]);
      }
    }
    if (!edges.length) break;
    const add = edges.map(([a, b]) => makeFace(a, b, w)).filter((f): f is Face => f !== null);
    if (!add.length) break;
    faces = [...keep, ...add];
  }
  const l = bary(best.v as unknown as Vtx[]) ?? [1, 0, 0], pa: V3 = [0, 0, 0], pb: V3 = [0, 0, 0];
  best.v.forEach((p, i) => { for (let k = 0; k < 3; k++) { pa[k] += l[i] * p.a[k]; pb[k] += l[i] * p.b[k]; } });
  const n = mul3(best.n, -1); // moving A along n by the depth separates the pair
  return { d: -Math.max(0, best.d) - r, pa: sub3(pa, mul3(n, A.r)), pb: add3(pb, mul3(n, B.r)), n };
}

/** Straight-line translation with constant-rate rotation about the shape origin, for t in [0, 1]. */
export interface Motion { T: Pose; v: V3; w: V3 }
export const at = (M: Motion, t: number): Pose => ({ R: rmul(expSO3(mul3(M.w, t)), M.T.R), p: add3(M.T.p, mul3(M.v, t)) });
/**
 * First time of contact by conservative advancement, or null. Never steps past a contact: each advance is the
 * current distance over a bound on the closing speed. `tol` is the distance reported as touching.
 */
export function timeOfImpact(A: Convex, MA: Motion, B: Convex, MB: Motion, tol = 1e-6): number | null {
  const bound = norm3(sub3(MA.v, MB.v)) + norm3(MA.w) * radiusOf(A) + norm3(MB.w) * radiusOf(B);
  let t = 0;
  for (let it = 0; it < 10000; it++) {
    const d = proximity(A, at(MA, t), B, at(MB, t)).d;
    if (d <= tol) return t;
    if (bound <= 0) return null;
    t += (d - 0.5 * tol) / bound;
    if (t >= 1) return null;
  }
  return t;
}
/** Signed distance of a point against a shape. */
export const pointDistance = (s: Convex, T: Pose, p: V3): number => proximity({ kind: 'point', r: 0 }, { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p }, s, T).d;
