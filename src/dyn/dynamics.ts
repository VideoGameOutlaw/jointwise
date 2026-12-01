/**
 * Rigid-body algorithms on kinematic trees. Every spatial quantity is expressed in the world frame at the
 * world origin ([angular; linear] motion, [moment; force] wrench), so the recursions carry no transforms.
 */
import { Mat, cholesky, cholSolve } from '../math/linalg.ts';
import { type Pose, add3, cross, dot3, pmul, rmul, rT, rot } from '../math/lie.ts';
import { type Frame, type Model, forwardKinematics } from '../model/model.ts';

export type S6 = Float64Array;

export function crossM(v: ArrayLike<number>, m: ArrayLike<number>): S6 {
  const o = new Float64Array(6);
  o[0] = v[1] * m[2] - v[2] * m[1]; o[1] = v[2] * m[0] - v[0] * m[2]; o[2] = v[0] * m[1] - v[1] * m[0];
  o[3] = v[1] * m[5] - v[2] * m[4] + v[4] * m[2] - v[5] * m[1];
  o[4] = v[2] * m[3] - v[0] * m[5] + v[5] * m[0] - v[3] * m[2];
  o[5] = v[0] * m[4] - v[1] * m[3] + v[3] * m[1] - v[4] * m[0];
  return o;
}
export function crossF(v: ArrayLike<number>, f: ArrayLike<number>): S6 {
  const o = new Float64Array(6);
  o[0] = v[1] * f[2] - v[2] * f[1] + v[4] * f[5] - v[5] * f[4];
  o[1] = v[2] * f[0] - v[0] * f[2] + v[5] * f[3] - v[3] * f[5];
  o[2] = v[0] * f[1] - v[1] * f[0] + v[3] * f[4] - v[4] * f[3];
  o[3] = v[1] * f[5] - v[2] * f[4]; o[4] = v[2] * f[3] - v[0] * f[5]; o[5] = v[0] * f[4] - v[1] * f[3];
  return o;
}
export const dot6 = (a: ArrayLike<number>, b: ArrayLike<number>): number =>
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5];
export function mat6v(I: Float64Array, v: ArrayLike<number>): S6 {
  const o = new Float64Array(6);
  for (let i = 0, k = 0; i < 6; i++, k += 6) o[i] = I[k] * v[0] + I[k + 1] * v[1] + I[k + 2] * v[2] + I[k + 3] * v[3] + I[k + 4] * v[4] + I[k + 5] * v[5];
  return o;
}
function acc(a: S6, b: ArrayLike<number>, s = 1): void { for (let i = 0; i < 6; i++) a[i] += s * b[i]; }

/** Spatial inertia at the world origin. */
function worldInertia(mass: number, c: ArrayLike<number>, I: number[]): Float64Array {
  const o = new Float64Array(36), x = c[0], y = c[1], z = c[2], hx = mass * x, hy = mass * y, hz = mass * z;
  o[0] = I[0] + hy * y + hz * z; o[7] = I[4] + hx * x + hz * z; o[14] = I[8] + hx * x + hy * y;
  o[1] = o[6] = I[1] - hx * y; o[2] = o[12] = I[2] - hx * z; o[8] = o[13] = I[5] - hy * z;
  o[4] = o[24] = -hz; o[5] = o[30] = hy; o[9] = o[19] = hz; o[11] = o[31] = -hx; o[15] = o[20] = -hy; o[16] = o[26] = hx;
  o[21] = o[28] = o[35] = mass;
  return o;
}

export interface Kin {
  X: Pose[];
  /** World motion subspace column for each velocity index. */
  S: S6[];
  v: S6[];
}

export function kinematics(m: Model, q: ArrayLike<number>, qd?: ArrayLike<number>): Kin {
  const X = forwardKinematics(m, q), S: S6[] = [], v: S6[] = [];
  m.bodies.forEach((b, i) => {
    const { R, p } = X[i];
    const col = (w: ArrayLike<number> | null, l: ArrayLike<number> | null): void => {
      const s = new Float64Array(6);
      if (w) { s.set(w, 0); s.set(cross(p, w), 3); }
      if (l) s.set(l, 3);
      S.push(s);
    };
    if (b.type === 'revolute') col(rot(R, b.axis), null);
    else if (b.type === 'prismatic') col(null, rot(R, b.axis));
    else if (b.nv >= 3) {
      for (let k = 0; k < 3; k++) col([R[k], R[k + 3], R[k + 6]], null);
      if (b.type === 'floating') for (let k = 0; k < 3; k++) col(null, [R[k], R[k + 3], R[k + 6]]);
    }
    const vi = b.parent < 0 ? new Float64Array(6) : v[b.parent].slice();
    if (qd) for (let k = 0; k < b.nv; k++) acc(vi, S[b.iv + k], qd[b.iv + k]);
    v.push(vi);
  });
  return { X, S, v };
}
export function inertias(m: Model, X: Pose[]): Float64Array[] {
  return m.bodies.map((b, i) => {
    if (b.mass === 0 && b.Ic.every((x) => x === 0)) return new Float64Array(36);
    return worldInertia(b.mass, add3(X[i].p, rot(X[i].R, b.com)), rmul(rmul(X[i].R, b.Ic), rT(X[i].R)));
  });
}
const gravityAcc = (m: Model): S6 => Float64Array.from([0, 0, 0, -m.gravity[0], -m.gravity[1], -m.gravity[2]]);

/** External wrenches, one per body, world frame at the world origin. */
export type Wrenches = (ArrayLike<number> | null | undefined)[];

/** Recursive Newton-Euler inverse dynamics. Joint damping is not included. */
export function rnea(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>, qdd: ArrayLike<number>, fext?: Wrenches): Float64Array {
  const k = kinematics(m, q, qd), I = inertias(m, k.X), a: S6[] = [], f: S6[] = [], tau = new Float64Array(m.nv);
  m.bodies.forEach((b, i) => {
    const ai = b.parent < 0 ? gravityAcc(m) : a[b.parent].slice();
    for (let s = b.iv; s < b.iv + b.nv; s++) { acc(ai, k.S[s], qdd[s]); acc(ai, crossM(k.v[i], k.S[s]), qd[s]); }
    a.push(ai);
    const fi = mat6v(I[i], ai);
    acc(fi, crossF(k.v[i], mat6v(I[i], k.v[i])));
    const e = fext?.[i];
    if (e) acc(fi, e, -1);
    f.push(fi);
  });
  for (let i = m.bodies.length - 1; i >= 0; i--) {
    const b = m.bodies[i];
    for (let s = b.iv; s < b.iv + b.nv; s++) tau[s] = dot6(k.S[s], f[i]);
    if (b.parent >= 0) acc(f[b.parent], f[i]);
  }
  return tau;
}
export const biasForce = (m: Model, q: ArrayLike<number>, qd: ArrayLike<number>, fext?: Wrenches): Float64Array => rnea(m, q, qd, new Float64Array(m.nv), fext);
export const gravityTorque = (m: Model, q: ArrayLike<number>): Float64Array => biasForce(m, q, new Float64Array(m.nv));

/** Composite rigid-body algorithm: joint-space mass matrix. */
export function crba(m: Model, q: ArrayLike<number>, kin?: Kin): Mat {
  const k = kin ?? kinematics(m, q), I = inertias(m, k.X), M = new Mat(m.nv, m.nv);
  for (let i = m.bodies.length - 1; i >= 0; i--) {
    const b = m.bodies[i];
    if (b.parent >= 0) for (let x = 0; x < 36; x++) I[b.parent][x] += I[i][x];
    for (let s = b.iv; s < b.iv + b.nv; s++) {
      const F = mat6v(I[i], k.S[s]);
      for (let j = i; j >= 0; j = m.bodies[j].parent) {
        const bj = m.bodies[j];
        for (let t = bj.iv; t < bj.iv + bj.nv; t++) { const x = dot6(k.S[t], F); M.set(s, t, x); M.set(t, s, x); }
      }
    }
  }
  return M;
}

/** Articulated-body algorithm: forward dynamics in O(n). */
export function aba(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>, tau: ArrayLike<number>, fext?: Wrenches): Float64Array {
  const k = kinematics(m, q, qd), IA = inertias(m, k.X), N = m.bodies.length;
  const c: S6[] = [], pA: S6[] = [], U: S6[][] = [], Dinv: Mat[] = [], u: Float64Array[] = [];
  m.bodies.forEach((b, i) => {
    const ci = new Float64Array(6);
    for (let s = b.iv; s < b.iv + b.nv; s++) acc(ci, crossM(k.v[i], k.S[s]), qd[s]);
    c.push(ci);
    const p = crossF(k.v[i], mat6v(IA[i], k.v[i]));
    const e = fext?.[i];
    if (e) acc(p, e, -1);
    pA.push(p);
  });
  for (let i = N - 1; i >= 0; i--) {
    const b = m.bodies[i], n = b.nv;
    const Ui: S6[] = [], ui = new Float64Array(n), D = new Mat(n, n);
    for (let s = 0; s < n; s++) { Ui.push(mat6v(IA[i], k.S[b.iv + s])); ui[s] = tau[b.iv + s] - dot6(k.S[b.iv + s], pA[i]); }
    for (let s = 0; s < n; s++) for (let t = 0; t < n; t++) D.set(s, t, dot6(k.S[b.iv + s], Ui[t]));
    const Di = new Mat(n, n);
    if (n === 1) {
      if (!(D.d[0] > 0)) throw new Error(`body ${b.name} carries no inertia along its joint`);
      Di.d[0] = 1 / D.d[0];
    } else if (n > 1) {
      const L = cholesky(D);
      if (!L) throw new Error(`body ${b.name} carries no inertia along its joint`);
      for (let s = 0; s < n; s++) { const e = new Float64Array(n); e[s] = 1; const x = cholSolve(L, e); for (let t = 0; t < n; t++) Di.set(t, s, x[t]); }
    }
    U[i] = Ui; Dinv[i] = Di; u[i] = ui;
    if (b.parent < 0) continue;
    const Ia = IA[i];
    for (let s = 0; s < n; s++) for (let t = 0; t < n; t++) {
      const d = Di.at(s, t);
      for (let x = 0; x < 6; x++) { const y = Ui[s][x] * d; for (let z = 0; z < 6; z++) Ia[x * 6 + z] -= y * Ui[t][z]; }
    }
    const pa = pA[i].slice();
    acc(pa, mat6v(Ia, c[i]));
    const w = Di.mulv(ui);
    for (let s = 0; s < n; s++) acc(pa, Ui[s], w[s]);
    const P = IA[b.parent];
    for (let x = 0; x < 36; x++) P[x] += Ia[x];
    acc(pA[b.parent], pa);
  }
  const a: S6[] = [], qdd = new Float64Array(m.nv);
  m.bodies.forEach((b, i) => {
    const ai = b.parent < 0 ? gravityAcc(m) : a[b.parent].slice();
    acc(ai, c[i]);
    const r = u[i].slice();
    for (let s = 0; s < b.nv; s++) r[s] -= dot6(U[i][s], ai);
    const x = Dinv[i].mulv(r);
    for (let s = 0; s < b.nv; s++) { qdd[b.iv + s] = x[s]; acc(ai, k.S[b.iv + s], x[s]); }
    a.push(ai);
  });
  return qdd;
}

/** Forward dynamics through the mass matrix; slower than ABA, used as a cross-check and by constrained solvers. */
export function fdCRBA(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>, tau: ArrayLike<number>): Float64Array {
  const L = cholesky(crba(m, q));
  if (!L) throw new Error('mass matrix is not positive definite');
  const h = biasForce(m, q, qd);
  return cholSolve(L, Float64Array.from(h, (x, i) => tau[i] - x));
}

/** 6 x nv Jacobian of a frame, world-aligned axes at the frame origin, rows [w; v]. */
export function frameJacobian(m: Model, k: Kin, f: Frame): Mat {
  const J = new Mat(6, m.nv), p = pmul(k.X[f.body], f.pose).p;
  for (let i = f.body; i >= 0; i = m.bodies[i].parent) {
    const b = m.bodies[i];
    for (let s = b.iv; s < b.iv + b.nv; s++) {
      const S = k.S[s], l = add3([S[3], S[4], S[5]], cross(S, p));
      for (let x = 0; x < 3; x++) { J.set(x, s, S[x]); J.set(3 + x, s, l[x]); }
    }
  }
  return J;
}
/** 3 x nv Jacobian of a point fixed in a body (point given in body coordinates). */
export function pointJacobian(m: Model, k: Kin, body: number, point: ArrayLike<number>): Mat {
  return frameJacobian(m, k, { name: '', body, pose: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p: [point[0], point[1], point[2]] } }).block(3, 0, 3, m.nv);
}
/** Jdot·qd for a frame: the acceleration [angular, linear] it would have with qdd = 0 and no gravity. */
export function biasAcceleration(m: Model, k: Kin, qd: ArrayLike<number>, f: Frame): Float64Array {
  const chain: number[] = [];
  for (let i = f.body; i >= 0; i = m.bodies[i].parent) chain.push(i);
  const a = new Float64Array(6);
  for (const i of chain.reverse()) { const b = m.bodies[i]; for (let s = b.iv; s < b.iv + b.nv; s++) acc(a, crossM(k.v[i], k.S[s]), qd[s]); }
  const p = pmul(k.X[f.body], f.pose).p, v = k.v[f.body];
  const vp = add3([v[3], v[4], v[5]], cross(v, p));
  const lin = add3(add3([a[3], a[4], a[5]], cross(a, p)), cross(v, vp));
  return Float64Array.from([a[0], a[1], a[2], ...lin]);
}

export function kineticEnergy(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>): number {
  const k = kinematics(m, q, qd), I = inertias(m, k.X);
  let t = 0;
  m.bodies.forEach((_, i) => { t += 0.5 * dot6(k.v[i], mat6v(I[i], k.v[i])); });
  return t;
}
export function potentialEnergy(m: Model, q: ArrayLike<number>): number {
  const X = forwardKinematics(m, q);
  let u = 0;
  m.bodies.forEach((b, i) => { u -= b.mass * dot3(m.gravity, add3(X[i].p, rot(X[i].R, b.com))); });
  return u;
}
export const energy = (m: Model, q: ArrayLike<number>, qd: ArrayLike<number>): number => kineticEnergy(m, q, qd) + potentialEnergy(m, q);

/** Centre of mass, its velocity, and the centroidal momentum [angular about the CoM; linear] with its 6 x nv matrix. */
export function centroidal(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>): { mass: number; com: number[]; vcom: number[]; h: Float64Array; A: Mat } {
  const k = kinematics(m, q, qd), I = inertias(m, k.X);
  let mass = 0;
  const mc = [0, 0, 0];
  m.bodies.forEach((b, i) => {
    const c = add3(k.X[i].p, rot(k.X[i].R, b.com));
    mass += b.mass;
    for (let x = 0; x < 3; x++) mc[x] += b.mass * c[x];
  });
  const com = mc.map((x) => x / mass), A = new Mat(6, m.nv);
  for (let i = m.bodies.length - 1; i >= 0; i--) {
    const b = m.bodies[i];
    for (let s = b.iv; s < b.iv + b.nv; s++) {
      const F = mat6v(I[i], k.S[s]), n = cross(com, [F[3], F[4], F[5]]);
      for (let x = 0; x < 3; x++) { A.set(x, s, F[x] - n[x]); A.set(3 + x, s, F[3 + x]); }
    }
    if (b.parent >= 0) for (let x = 0; x < 36; x++) I[b.parent][x] += I[i][x];
  }
  const h = A.mulv(qd);
  return { mass, com, vcom: [h[3] / mass, h[4] / mass, h[5] / mass], h, A };
}
/** Gradient of kinetic energy with respect to configuration (tangent), velocities held fixed. */
export function dKinetic(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>): Float64Array {
  const k = kinematics(m, q, qd), I = inertias(m, k.X), h: S6[] = m.bodies.map((_, i) => mat6v(I[i], k.v[i])), o = new Float64Array(m.nv);
  for (let i = m.bodies.length - 1; i >= 0; i--) {
    const b = m.bodies[i];
    for (let s = b.iv; s < b.iv + b.nv; s++) if (b.parent >= 0) o[s] = dot6(h[i], crossM(k.v[b.parent], k.S[s]));
    if (b.parent >= 0) acc(h[b.parent], h[i]);
  }
  return o;
}
