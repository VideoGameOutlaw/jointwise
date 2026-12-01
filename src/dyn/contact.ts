/** Constrained dynamics: bilateral constraints (contacts held, closed loops) and time stepping with friction cones. */
import { Mat, cholesky, cholSolve, dot, LU } from '../math/linalg.ts';
import { add3, papply, sub3, type V3 } from '../math/lie.ts';
import { type Model, integrate } from '../model/model.ts';
import { biasAcceleration, biasForce, crba, kinematics, pointJacobian, type Kin } from './dynamics.ts';
import type { State } from './integrators.ts';

export interface ContactPoint { body: number; point: V3; radius?: number }
export interface Plane { n: V3; d: number; mu: number }

const pointFrame = (body: number, p: V3) => ({ name: '', body, pose: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p } });
function massChol(m: Model, q: ArrayLike<number>, k: Kin): Mat {
  const L = cholesky(crba(m, q, k));
  if (!L) throw new Error('mass matrix is not positive definite');
  return L;
}

/** Position error of every closed loop (3 per loop). */
export function loopError(m: Model, q: ArrayLike<number>): number[] {
  const X = kinematics(m, q).X;
  return m.loops.flatMap((l) => sub3(papply(X[l.bodyA], l.pointA), papply(X[l.bodyB], l.pointB)));
}
export function loopJacobian(m: Model, k: Kin): Mat {
  const J = new Mat(3 * m.loops.length, m.nv);
  m.loops.forEach((l, i) => J.setBlock(3 * i, 0, pointJacobian(m, k, l.bodyA, l.pointA).minus(pointJacobian(m, k, l.bodyB, l.pointB))));
  return J;
}

/** Gauss-Newton projection of a configuration onto the loop closure manifold. Returns the residual norm too. */
export function closeLoops(m: Model, q0: ArrayLike<number>, iters = 50): { q: Float64Array; residual: number } {
  let q: Float64Array = Float64Array.from(q0);
  let res = Infinity;
  for (let it = 0; it < iters; it++) {
    const e = loopError(m, q);
    res = Math.hypot(...e);
    if (res < 1e-13) break;
    const J = loopJacobian(m, kinematics(m, q)), A = J.mul(J.T);
    for (let i = 0; i < A.r; i++) A.add(i, i, 1e-12);
    const dx = J.tmulv(new LU(A).solve(e));
    q = integrate(m, q, dx, -1);
  }
  return { q, residual: res };
}

export interface HeldResult { qdd: Float64Array; force: Float64Array; J: Mat }
/**
 * Forward dynamics with points held at rest and loops closed, as the KKT system
 *   M a + h = tau + Jᵀ f,   J a + J̇ v = −2αJv − α²e.
 * Redundant rows (a planar loop has one) are handled by a tiny diagonal term.
 */
export function heldDynamics(m: Model, s: State, tau: ArrayLike<number>, points: ContactPoint[], alpha = 0): HeldResult {
  const k = kinematics(m, s.q, s.v), nc = 3 * (points.length + m.loops.length), J = new Mat(nc, m.nv), g = new Float64Array(nc);
  points.forEach((c, i) => {
    J.setBlock(3 * i, 0, pointJacobian(m, k, c.body, c.point));
    const b = biasAcceleration(m, k, s.v, pointFrame(c.body, c.point));
    for (let x = 0; x < 3; x++) g[3 * i + x] = b[3 + x];
  });
  const base = 3 * points.length, e = loopError(m, s.q);
  J.setBlock(base, 0, loopJacobian(m, k));
  m.loops.forEach((l, i) => {
    const a = biasAcceleration(m, k, s.v, pointFrame(l.bodyA, l.pointA)), b = biasAcceleration(m, k, s.v, pointFrame(l.bodyB, l.pointB));
    for (let x = 0; x < 3; x++) g[base + 3 * i + x] = a[3 + x] - b[3 + x] + alpha * alpha * e[3 * i + x];
  });
  const Jv = J.mulv(s.v);
  for (let i = 0; i < nc; i++) g[i] += 2 * alpha * Jv[i];
  const L = massChol(m, s.q, k), h = biasForce(m, s.q, s.v), rhs = Float64Array.from(h, (x, i) => tau[i] - x), a0 = cholSolve(L, rhs);
  if (nc === 0) return { qdd: a0, force: new Float64Array(0), J };
  const MiJT = new Mat(m.nv, nc);
  for (let i = 0; i < nc; i++) { const x = cholSolve(L, J.row(i)); for (let j = 0; j < m.nv; j++) MiJT.set(j, i, x[j]); }
  const G = J.mul(MiJT), tr = G.maxAbs();
  for (let i = 0; i < nc; i++) G.add(i, i, 1e-11 * tr);
  const r = J.mulv(a0);
  const force = new LU(G).solve(Float64Array.from(r, (x, i) => -x - g[i]));
  const d = MiJT.mulv(force);
  return { qdd: a0.map((x, i) => x + d[i]), force, J };
}

export interface ContactProblem { G: Mat; b: Float64Array; mu: number[]; nLoop: number; nContact: number }
/** Per-contact impulses [normal, t1, t2] first, loop impulses after. */
export interface StepReport { state: State; impulses: Float64Array; active: { point: number; plane: number; p: V3; impulse: V3 }[]; iterations: number; residual: number }

/**
 * Projected Gauss-Seidel on the exact second-order friction cone. At a fixed point every contact satisfies Signorini
 * and Coulomb with maximum dissipation.
 */
export function solveCone(P: ContactProblem, warm?: ArrayLike<number>, iters = 400, tol = 1e-10): { p: Float64Array; iterations: number; residual: number } {
  const { G, b, mu, nContact, nLoop } = P, n = G.r, p = warm ? Float64Array.from(warm) : new Float64Array(n);
  const rel = (i: number): number => { let s = b[i]; for (let j = 0, o = i * n; j < n; j++) s += G.d[o + j] * p[j]; return s; };
  let it = 0, change = Infinity;
  for (; it < iters && change > tol; it++) {
    change = 0;
    const upd = (i: number, v: number): void => { change = Math.max(change, Math.abs(v - p[i]) * G.at(i, i)); p[i] = v; };
    for (let c = 0; c < nContact; c++) {
      const i = 3 * c;
      upd(i, Math.max(0, p[i] - rel(i) / (G.at(i, i) + 1e-12)));
      const step = 1 / (G.at(i + 1, i + 1) + G.at(i + 2, i + 2) + 1e-12);
      const x = p[i + 1] - step * rel(i + 1), y = p[i + 2] - step * rel(i + 2), r = Math.hypot(x, y), lim = mu[c] * p[i], k = r > lim ? (r > 0 ? lim / r : 0) : 1;
      upd(i + 1, x * k); upd(i + 2, y * k);
    }
    for (let i = 3 * nContact; i < 3 * nContact + nLoop; i++) upd(i, p[i] - rel(i) / (G.at(i, i) + 1e-12));
  }
  let residual = 0;
  for (let c = 0; c < nContact; c++) { const i = 3 * c, v = rel(i); residual = Math.max(residual, -v, Math.abs(v * p[i])); }
  return { p, iterations: it, residual };
}

/** Lemke's complementary pivoting for w = Mz + q, w,z >= 0, wᵀz = 0. Returns null on ray termination. */
export function lemke(M: Mat, q: ArrayLike<number>): Float64Array | null {
  const n = M.r, W = 2 * n + 2, T = new Mat(n, W), basis = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < n; i++) {
    T.set(i, i, 1);
    for (let j = 0; j < n; j++) T.set(i, n + j, -M.at(i, j));
    T.set(i, 2 * n, -1); T.set(i, 2 * n + 1, q[i]);
  }
  let r = 0;
  for (let i = 1; i < n; i++) if (q[i] < q[r]) r = i;
  if (n === 0 || q[r] >= 0) return new Float64Array(n);
  const pivot = (row: number, col: number): void => {
    const f = 1 / T.at(row, col);
    for (let j = 0; j < W; j++) T.set(row, j, T.at(row, j) * f);
    for (let i = 0; i < n; i++) if (i !== row) { const g = T.at(i, col); if (g !== 0) for (let j = 0; j < W; j++) T.add(i, j, -g * T.at(row, j)); }
  };
  let enter = 2 * n;
  for (let it = 0; it < 50 * n + 100; it++) {
    const leave = basis[r];
    pivot(r, enter);
    basis[r] = enter;
    if (leave === 2 * n) {
      const z = new Float64Array(n);
      basis.forEach((b, i) => { if (b >= n && b < 2 * n) z[b - n] = Math.max(0, T.at(i, W - 1)); });
      return z;
    }
    enter = leave < n ? leave + n : leave - n;
    let best = Infinity, bi = -1;
    for (let i = 0; i < n; i++) if (T.at(i, enter) > 1e-11) {
      const ratio = T.at(i, W - 1) / T.at(i, enter);
      if (ratio < best - 1e-13 || (Math.abs(ratio - best) <= 1e-13 && basis[i] === 2 * n)) { best = ratio; bi = i; }
    }
    if (bi < 0) return null;
    r = bi;
  }
  return null;
}

/** Stewart-Trinkle LCP with a polyhedral friction cone of `dirs` facets. Contacts only. */
export function solvePyramid(P: ContactProblem, dirs = 8): Float64Array | null {
  const nc = P.nContact, N = nc * (dirs + 2);
  const D: number[][] = [];
  for (let c = 0; c < nc; c++) { const r = new Array<number>(3 * nc).fill(0); r[3 * c] = 1; D.push(r); }
  for (let c = 0; c < nc; c++) for (let k = 0; k < dirs; k++) {
    const r = new Array<number>(3 * nc).fill(0), a = (2 * Math.PI * k) / dirs;
    r[3 * c + 1] = Math.cos(a); r[3 * c + 2] = Math.sin(a); D.push(r);
  }
  const Dm = Mat.rows(D), A = Dm.mul(P.G.block(0, 0, 3 * nc, 3 * nc)).mul(Dm.T), M = new Mat(N, N), q = new Float64Array(N);
  M.setBlock(0, 0, A);
  q.set(Dm.mulv(P.b.subarray(0, 3 * nc)), 0);
  for (let c = 0; c < nc; c++) {
    const l = nc * (dirs + 1) + c;
    M.set(l, c, P.mu[c]);
    for (let k = 0; k < dirs; k++) { const f = nc + c * dirs + k; M.set(f, l, 1); M.set(l, f, -1); }
  }
  for (let i = 0; i < N; i++) M.add(i, i, 1e-12);
  const z = lemke(M, q);
  return z ? Dm.tmulv(z.subarray(0, nc * (dirs + 1))) : null;
}

function tangents(n: V3): [V3, V3] {
  const a: V3 = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const d = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
  const t = [a[0] - d * n[0], a[1] - d * n[1], a[2] - d * n[2]], l = Math.hypot(...t);
  const t1: V3 = [t[0] / l, t[1] / l, t[2] / l];
  return [t1, [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]]];
}

/** One velocity-level time step with contacts against planes, friction cones and closed loops. */
export function stepContact(m: Model, s: State, h: number, tau: ArrayLike<number>, points: ContactPoint[], planes: Plane[], opt: { margin?: number; method?: 'cone' | 'pyramid' } = {}): StepReport {
  const k = kinematics(m, s.q, s.v), L = massChol(m, s.q, k), bias = biasForce(m, s.q, s.v);
  const t = Float64Array.from(bias, (x, i) => tau[i] - x);
  for (const b of m.bodies) for (let i = b.iv; i < b.iv + b.nv; i++) t[i] -= b.damping * s.v[i];
  const a0 = cholSolve(L, t), vf = s.v.map((x, i) => x + h * a0[i]);
  const rows: Float64Array[] = [], b: number[] = [], mu: number[] = [], meta: { point: number; plane: number; p: V3; basis: V3[] }[] = [];
  points.forEach((c, ci) => planes.forEach((pl, pi) => {
    const p = papply(k.X[c.body], c.point), gap = dot(pl.n, p) - pl.d - (c.radius ?? 0);
    if (gap > (opt.margin ?? 0.02)) return;
    const J = pointJacobian(m, k, c.body, c.point), [t1, t2] = tangents(pl.n);
    // velocity of the material point touching the plane, offset by the foot radius
    if (c.radius) {
      const X = k.X[c.body], off = add3(p, [-pl.n[0] * c.radius, -pl.n[1] * c.radius, -pl.n[2] * c.radius]);
      const d = sub3(off, X.p), R = X.R, local: V3 = [R[0] * d[0] + R[3] * d[1] + R[6] * d[2], R[1] * d[0] + R[4] * d[1] + R[7] * d[2], R[2] * d[0] + R[5] * d[1] + R[8] * d[2]];
      J.d.set(pointJacobian(m, k, c.body, local).d);
    }
    [pl.n, t1, t2].forEach((dir, x) => {
      const r = J.tmulv(dir);
      rows.push(r);
      b.push(dot(r, vf) + (x === 0 ? (gap > 0 ? gap / h : Math.max(-0.5, (0.2 * gap) / h)) : 0));
    });
    mu.push(pl.mu);
    meta.push({ point: ci, plane: pi, p, basis: [pl.n, t1, t2] });
  }));
  const nC = meta.length;
  if (m.loops.length) {
    const J = loopJacobian(m, k), e = loopError(m, s.q);
    for (let i = 0; i < J.r; i++) { const r = J.row(i); rows.push(r); b.push(dot(r, vf) + (0.2 * e[i]) / h); }
  }
  const n = rows.length, MiJT = rows.map((r) => cholSolve(L, r)), G = new Mat(n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) G.set(i, j, dot(rows[i], MiJT[j]));
  const P: ContactProblem = { G, b: Float64Array.from(b), mu, nContact: nC, nLoop: n - 3 * nC };
  let p = new Float64Array(n), iterations = 0, residual = 0;
  if (n) {
    const pyr = opt.method === 'pyramid' && n === 3 * nC ? solvePyramid(P) : null;
    if (pyr) p = Float64Array.from(pyr);
    else { const r = solveCone(P); p = Float64Array.from(r.p); iterations = r.iterations; residual = r.residual; }
  }
  const v = vf.slice();
  for (let i = 0; i < n; i++) for (let j = 0; j < m.nv; j++) v[j] += MiJT[i][j] * p[i];
  const active = meta.map((c, i) => {
    const f: V3 = [0, 0, 0];
    c.basis.forEach((d, x) => { for (let y = 0; y < 3; y++) f[y] += d[y] * p[3 * i + x]; });
    return { point: c.point, plane: c.plane, p: c.p, impulse: f };
  });
  return { state: { q: integrate(m, s.q, v, h), v }, impulses: p, active, iterations, residual };
}
