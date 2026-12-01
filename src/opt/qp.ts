/**
 * Convex quadratic programs  min ½xᵀPx + qᵀx  s.t.  Ax = b, Gx <= h.
 * Dense: Mehrotra predictor-corrector interior point. Sparse: ADMM on l <= Ax <= u with a quasi-definite LDL.
 */
import { Mat, LU, dot, maxAbs } from '../math/linalg.ts';
import { SparseLDL, SymBuilder } from '../math/sparse.ts';

export interface QP { P: Mat; q: ArrayLike<number>; A?: Mat; b?: ArrayLike<number>; G?: Mat; h?: ArrayLike<number> }
export interface QPResult { x: Float64Array; y: Float64Array; z: Float64Array; status: 'optimal' | 'infeasible' | 'maxiter'; iterations: number; gap: number; residual: number }

export function solveQP(p: QP, o: { tol?: number; maxIter?: number; elastic?: boolean } = {}): QPResult {
  const n = p.P.r, A = p.A ?? new Mat(0, n), G = p.G ?? new Mat(0, n), b = p.b ?? [], h = p.h ?? [], me = A.r, mi = G.r, tol = o.tol ?? 1e-9;
  const x = new Float64Array(n), y = new Float64Array(me), z = new Float64Array(mi).fill(1), s = new Float64Array(mi).fill(1);
  const reg = 1e-11 * (1 + p.P.maxAbs());
  const factor = (w: Float64Array): LU => {
    const K = new Mat(n + me, n + me);
    for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) K.set(i, j, p.P.at(i, j)); K.add(i, i, reg); }
    for (let r = 0; r < mi; r++) for (let i = 0; i < n; i++) { const a = G.at(r, i) * w[r]; if (a !== 0) for (let j = 0; j < n; j++) K.add(i, j, a * G.at(r, j)); }
    for (let r = 0; r < me; r++) { for (let j = 0; j < n; j++) { K.set(n + r, j, A.at(r, j)); K.set(j, n + r, A.at(r, j)); } K.add(n + r, n + r, -1e-12); }
    return new LU(K);
  };
  const kkt = (f: LU, w: Float64Array, r1: ArrayLike<number>, r2: ArrayLike<number>, r3: Float64Array): { dx: Float64Array; dy: Float64Array; dz: Float64Array } => {
    // P dx + Aᵀdy + Gᵀdz = r1 ; A dx = r2 ; G dx − dz/w = r3
    const wr = r3.map((v, i) => v * w[i]), g = G.tmulv(wr), rhs = new Float64Array(n + me);
    for (let i = 0; i < n; i++) rhs[i] = r1[i] + g[i];
    for (let i = 0; i < me; i++) rhs[n + i] = r2[i];
    const sol = f.solve(rhs), dx = sol.slice(0, n), gd = G.mulv(dx);
    return { dx, dy: sol.slice(n), dz: gd.map((v, i) => w[i] * (v - r3[i])) };
  };
  if (mi === 0) {
    const f = factor(z), r = kkt(f, z, Float64Array.from(p.q, (v) => -v), b, new Float64Array(0));
    const res = maxAbs(p.P.mulv(r.dx).map((v, i) => v + p.q[i] + (me ? A.tmulv(r.dy)[i] : 0)));
    const pr = me ? maxAbs(A.mulv(r.dx).map((v, i) => v - b[i])) : 0;
    return { x: r.dx, y: r.dy, z, status: pr < 1e-6 * (1 + maxAbs(b)) ? 'optimal' : 'infeasible', iterations: 1, gap: 0, residual: Math.max(res, pr) };
  }
  // start from the minimiser of the regularised problem, with strictly positive slacks
  {
    const w = new Float64Array(mi).fill(1), r = kkt(factor(w), w, Float64Array.from(p.q, (v) => -v), b, Float64Array.from(h));
    x.set(r.dx); y.set(r.dy);
    const gx = G.mulv(x);
    let a1 = -Infinity, a2 = -Infinity;
    for (let i = 0; i < mi; i++) { s[i] = h[i] - gx[i]; z[i] = r.dz[i]; a1 = Math.max(a1, -s[i]); a2 = Math.max(a2, -z[i]); }
    for (let i = 0; i < mi; i++) { if (a1 >= -1e-8) s[i] += 1 + a1; if (a2 >= -1e-8) z[i] += 1 + a2; }
  }
  const scale = 1 + Math.max(maxAbs(p.q), maxAbs(h), maxAbs(b));
  let it = 0, gap = Infinity, residual = Infinity, status: QPResult['status'] = 'maxiter';
  let best = { merit: Infinity, x: x.slice(), y: y.slice(), z: z.slice(), gap, residual };
  for (; it < (o.maxIter ?? 80); it++) {
    const Px = p.P.mulv(x), Ay = A.tmulv(y), Gz = G.tmulv(z), Ax = A.mulv(x), Gx = G.mulv(x);
    const rd = Px.map((v, i) => -(v + p.q[i] + Ay[i] + Gz[i])), rp = Ax.map((v, i) => b[i] - v), rg = Gx.map((v, i) => h[i] - v - s[i]);
    gap = dot(s, z);
    const mu = gap / mi;
    residual = Math.max(maxAbs(rd), maxAbs(rp), maxAbs(rg));
    const merit = Math.max(residual, mu);
    if (merit < best.merit) best = { merit, x: x.slice(), y: y.slice(), z: z.slice(), gap, residual };
    if (residual < tol * scale && mu < tol * scale) return { x, y, z, status: 'optimal', iterations: it, gap, residual };
    // Diverging multipliers are a Farkas certificate of primal infeasibility: Aᵀy + Gᵀz ≈ 0 with bᵀy + hᵀz < 0.
    const nz = Math.max(maxAbs(z), maxAbs(y));
    if (nz > 1e3 * scale && maxAbs(Ay.map((v, i) => v + Gz[i])) < 1e-6 * nz && dot(y, b) + dot(z, h) < -1e-9 * nz) { status = 'infeasible'; break; }
    if (!Number.isFinite(residual) || maxAbs(x) > 1e13) break;
    const w = z.map((v, i) => v / s[i]);
    let f: LU;
    try { f = factor(w); } catch { break; }
    const dir = (rc: Float64Array): { dx: Float64Array; dy: Float64Array; dz: Float64Array; ds: Float64Array } => {
      // s dz + z ds = rc, ds = rg − G dx  =>  G dx − dz/w = rg − rc/z
      const r3 = rg.map((v, i) => v - rc[i] / z[i]), k = kkt(f, w, rd, rp, r3), gd = G.mulv(k.dx);
      return { ...k, ds: gd.map((v, i) => rg[i] - v) };
    };
    const step = (v: Float64Array, d: Float64Array): number => { let a = 1; for (let i = 0; i < v.length; i++) if (d[i] < 0) a = Math.min(a, -v[i] / d[i]); return a; };
    const aff = dir(s.map((v, i) => -v * z[i])), aa = Math.min(step(s, aff.ds), step(z, aff.dz));
    let gA = 0;
    for (let i = 0; i < mi; i++) gA += (s[i] + aa * aff.ds[i]) * (z[i] + aa * aff.dz[i]);
    const sigma = Math.max(0, Math.min(1, gA / gap)) ** 3;
    const d = dir(s.map((v, i) => sigma * mu - v * z[i] - aff.ds[i] * aff.dz[i]));
    const a = Math.min(1, 0.995 * Math.min(step(s, d.ds), step(z, d.dz)));
    for (let i = 0; i < n; i++) x[i] += a * d.dx[i];
    for (let i = 0; i < me; i++) y[i] += a * d.dy[i];
    for (let i = 0; i < mi; i++) { z[i] = Math.max(1e-300, z[i] + a * d.dz[i]); s[i] = Math.max(1e-300, s[i] + a * d.ds[i]); }
  }
  if (status === 'maxiter') {
    // rounding stopped progress: hand back the best iterate seen
    if (best.merit < 1e-6 * scale) return { x: best.x, y: best.y, z: best.z, status: 'optimal', iterations: it, gap: best.gap, residual: best.residual };
  }
  if (status === 'maxiter' && !o.elastic && minimalViolation(A, b, G, h) > 1e-6 * scale) status = 'infeasible';
  return { x, y, z, status, iterations: it, gap, residual };
}

/** Smallest uniform violation of the constraints: an always-feasible elastic program, used to classify failures. */
function minimalViolation(A: Mat, b: ArrayLike<number>, G: Mat, h: ArrayLike<number>): number {
  const n = G.c, rows: Float64Array[] = [], rhs: number[] = [], put = (r: ArrayLike<number>, s: number, v: number): void => { const o = new Float64Array(n + 1); for (let i = 0; i < n; i++) o[i] = s * r[i]; o[n] = -1; rows.push(o); rhs.push(s * v); };
  for (let i = 0; i < G.r; i++) put(G.row(i), 1, h[i]);
  for (let i = 0; i < A.r; i++) { put(A.row(i), 1, b[i]); put(A.row(i), -1, b[i]); }
  const q = new Float64Array(n + 1);
  q[n] = 1;
  return solveQP({ P: Mat.eye(n + 1, 1e-9), q, G: Mat.rows(rows), h: rhs }, { tol: 1e-10, elastic: true }).x[n];
}

export type Triplet = [number, number, number];
export interface SparseQP { n: number; P: Triplet[]; q: ArrayLike<number>; A: Triplet[]; l: ArrayLike<number>; u: ArrayLike<number> }
export interface AdmmResult { x: Float64Array; y: Float64Array; status: 'optimal' | 'maxiter'; iterations: number; primal: number; dual: number; polished: boolean; nnzL: number }

/** OSQP-style ADMM with adaptive penalty and an active-set polish. P holds each symmetric entry once. */
export function solveAdmm(p: SparseQP, o: { tol?: number; maxIter?: number; rho?: number } = {}): AdmmResult {
  const { n } = p, m = p.l.length, tol = o.tol ?? 1e-7, sigma = 1e-6, alpha = 1.6;
  let rho = o.rho ?? 0.1;
  const rhoOf = (i: number): number => (p.u[i] - p.l[i] < 1e-12 ? 1e3 * rho : rho);
  const build = (): SparseLDL => {
    const b = new SymBuilder(n + m);
    for (const [i, j, v] of p.P) b.add(i, j, v);
    for (let i = 0; i < n; i++) b.add(i, i, sigma);
    for (const [i, j, v] of p.A) b.add(n + i, j, v);
    for (let i = 0; i < m; i++) b.add(n + i, n + i, -1 / rhoOf(i));
    return new SparseLDL(b);
  };
  const Pv = (x: ArrayLike<number>): Float64Array => { const y = new Float64Array(n); for (const [i, j, v] of p.P) { y[i] += v * x[j]; if (i !== j) y[j] += v * x[i]; } return y; };
  const Av = (x: ArrayLike<number>): Float64Array => { const y = new Float64Array(m); for (const [i, j, v] of p.A) y[i] += v * x[j]; return y; };
  const At = (y: ArrayLike<number>): Float64Array => { const x = new Float64Array(n); for (const [i, j, v] of p.A) x[j] += v * y[i]; return x; };
  const clip = (v: number, i: number): number => Math.min(p.u[i], Math.max(p.l[i], v));
  let F = build(), x = new Float64Array(n), y = new Float64Array(m), z = Float64Array.from({ length: m }, (_, i) => clip(0, i)), it = 0, pr = Infinity, du = Infinity;
  const nnzL = F.nnz, residuals = (xx: Float64Array, yy: Float64Array): [number, number] => {
    const ax = Av(xx), px = Pv(xx), aty = At(yy);
    return [maxAbs(ax.map((v, i) => v - clip(v, i))), maxAbs(px.map((v, i) => v + p.q[i] + aty[i]))];
  };
  for (; it < (o.maxIter ?? 8000); it++) {
    const rhs = new Float64Array(n + m);
    for (let i = 0; i < n; i++) rhs[i] = sigma * x[i] - p.q[i];
    for (let i = 0; i < m; i++) rhs[n + i] = z[i] - y[i] / rhoOf(i);
    const s = F.solve(rhs), xt = s.subarray(0, n), zt = z.map((v, i) => v + (s[n + i] - y[i]) / rhoOf(i));
    x = x.map((v, i) => alpha * xt[i] + (1 - alpha) * v);
    const zn = z.map((v, i) => clip(alpha * zt[i] + (1 - alpha) * v + y[i] / rhoOf(i), i));
    y = y.map((v, i) => v + rhoOf(i) * (alpha * zt[i] + (1 - alpha) * z[i] - zn[i]));
    z = zn;
    if (it % 25 !== 24) continue;
    const ax = Av(x), px = Pv(x), aty = At(y);
    pr = maxAbs(ax.map((v, i) => v - z[i])); du = maxAbs(px.map((v, i) => v + p.q[i] + aty[i]));
    const sp = Math.max(maxAbs(ax), maxAbs(z), 1e-9), sd = Math.max(maxAbs(px), maxAbs(aty), maxAbs(p.q), 1e-9);
    if (pr < tol * (1 + sp) && du < tol * (1 + sd)) { it++; break; }
    const k = Math.sqrt(pr / sp / Math.max(du / sd, 1e-12));
    if (k > 5 || k < 0.2) { rho = Math.min(1e6, Math.max(1e-6, rho * k)); F = build(); }
  }
  // polish: solve the equality problem on the active set
  let polished = false;
  const act: { i: number; v: number; s: number }[] = [];
  for (let i = 0; i < m; i++) { if (y[i] < -1e-9 || p.u[i] - p.l[i] < 1e-12) act.push({ i, v: p.l[i], s: -1 }); else if (y[i] > 1e-9) act.push({ i, v: p.u[i], s: 1 }); }
  try {
    const b = new SymBuilder(n + act.length), where = new Map(act.map((a, k) => [a.i, k]));
    for (const [i, j, v] of p.P) b.add(i, j, v);
    for (let i = 0; i < n; i++) b.add(i, i, 1e-9);
    for (const [i, j, v] of p.A) { const k = where.get(i); if (k !== undefined) b.add(n + k, j, v); }
    act.forEach((_, k) => b.add(n + k, n + k, -1e-9));
    const L = new SparseLDL(b), rhs = new Float64Array(n + act.length);
    for (let i = 0; i < n; i++) rhs[i] = -p.q[i];
    act.forEach((a, k) => { rhs[n + k] = a.v; });
    let sol = L.solve(rhs);
    for (let r = 0; r < 4; r++) { const res = b.mulv(sol); for (let i = 0; i < n; i++) res[i] -= 1e-9 * sol[i]; act.forEach((_, k) => { res[n + k] += 1e-9 * sol[n + k]; }); const d = L.solve(rhs.map((v, i) => v - res[i])); sol = sol.map((v, i) => v + d[i]); }
    const xp = sol.slice(0, n), yp = new Float64Array(m);
    act.forEach((a, k) => { yp[a.i] = sol[n + k]; });
    const [p1, d1] = residuals(xp, yp);
    const signs = act.every((a, k) => p.u[a.i] - p.l[a.i] < 1e-12 || sol[n + k] * a.s > -1e-9);
    if (signs && p1 <= Math.max(pr, 1e-9) && d1 <= Math.max(du, 1e-9)) { x = xp as Float64Array<ArrayBuffer>; y = yp; pr = p1; du = d1; polished = true; }
  } catch { /* a degenerate active set: keep the ADMM iterate */ }
  return { x, y, status: pr < 1e-4 * (1 + maxAbs(x)) && du < 1e-4 * (1 + maxAbs(p.q)) ? 'optimal' : 'maxiter', iterations: it, primal: pr, dual: du, polished, nnzL };
}
