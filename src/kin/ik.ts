/** Numerical inverse kinematics: damped least squares with limits, null-space objectives, and manipulability. */
import { Mat, cholesky, cholSolve, eigSym, LU, svd } from '../math/linalg.ts';
import { type Pose, pmul } from '../math/lie.ts';
import { Rng } from '../math/rng.ts';
import { type Frame, type Model, clampToLimits, difference, frameOf, integrate, poseError, randomConfig } from '../model/model.ts';
import { frameJacobian, kinematics } from '../dyn/dynamics.ts';

export interface IKOptions {
  maxIter?: number;
  tol?: number;
  damping?: number;
  /** Ignore orientation. */
  positionOnly?: boolean;
  /** Preferred tangent direction projected into the null space at each iteration. */
  nullObjective?: (q: Float64Array) => ArrayLike<number>;
  respectLimits?: boolean;
}
export interface IKResult { q: Float64Array; ok: boolean; error: number; iterations: number }

export function solveIK(m: Model, frame: Frame | string, target: Pose, q0: ArrayLike<number>, o: IKOptions = {}): IKResult {
  const f = typeof frame === 'string' ? frameOf(m, frame) : frame, tol = o.tol ?? 1e-9, limits = o.respectLimits ?? true;
  let q: Float64Array = Float64Array.from(q0), lam = o.damping ?? 1e-2;
  const err = (x: Float64Array): number[] => {
    const e = poseError(pmul(kinematics(m, x).X[f.body], f.pose), target);
    return o.positionOnly ? e.slice(3) : e;
  };
  let e = err(q), best = Math.hypot(...e), it = 0;
  for (; it < (o.maxIter ?? 200) && best > tol; it++) {
    let J = frameJacobian(m, kinematics(m, q), f);
    if (o.positionOnly) J = J.block(3, 0, 3, m.nv);
    // a joint pressed against its limit and pulled further out is frozen for this iteration
    const frozen = new Set<number>();
    let dq: Float64Array = new Float64Array(m.nv);
    for (let pass = 0; pass < 4; pass++) {
      const Jf = J.copy();
      for (const c of frozen) for (let r = 0; r < Jf.r; r++) Jf.set(r, c, 0);
      const A = Jf.mul(Jf.T);
      for (let i = 0; i < A.r; i++) A.add(i, i, lam * lam);
      const L = cholesky(A);
      if (!L) break;
      dq = Jf.tmulv(cholSolve(L, e));
      if (o.nullObjective) {
        const g = o.nullObjective(q), z = Float64Array.from(g, (x, i) => (frozen.has(i) ? 0 : x));
        const corr = Jf.tmulv(cholSolve(L, Jf.mulv(z)));
        for (let i = 0; i < m.nv; i++) dq[i] += z[i] - corr[i];
      }
      if (!limits) break;
      let more = false;
      for (const b of m.bodies) if (b.nq === 1 && !frozen.has(b.iv)) {
        const x = q[b.iq];
        if ((x <= b.lower + 1e-12 && dq[b.iv] < 0) || (x >= b.upper - 1e-12 && dq[b.iv] > 0)) { frozen.add(b.iv); more = true; }
      }
      if (!more) break;
    }
    let big = 0;
    for (const x of dq) big = Math.max(big, Math.abs(x));
    const s = big > 0.6 ? 0.6 / big : 1;
    let trial = integrate(m, q, dq, s);
    if (limits) trial = clampToLimits(m, trial);
    const en = err(trial), n = Math.hypot(...en);
    if (n < best || (o.nullObjective && n < best * 1.05 + 1e-3 && it < 20)) { q = trial; e = en; best = n; lam = Math.max(1e-7, lam * 0.4); }
    else { lam *= 3; if (lam > 1e3) break; }
  }
  return { q, ok: best <= tol, error: best, iterations: it };
}

/** Random restarts collecting distinct solutions. A sampling method: it can miss branches. */
export function solveIKAll(m: Model, frame: Frame | string, target: Pose, o: IKOptions & { restarts?: number; seed?: number; distinct?: number } = {}): Float64Array[] {
  const rng = new Rng(o.seed ?? 1), found: Float64Array[] = [];
  for (let k = 0; k < (o.restarts ?? 60); k++) {
    const r = solveIK(m, frame, target, randomConfig(m, rng), o);
    if (!r.ok) continue;
    const wrapped = r.q.slice();
    for (const b of m.bodies) if (b.type === 'revolute' && b.lower === -Infinity) wrapped[b.iq] = Math.atan2(Math.sin(wrapped[b.iq]), Math.cos(wrapped[b.iq]));
    if (!found.some((s) => difference(m, s, wrapped).every((x) => Math.abs(Math.atan2(Math.sin(x), Math.cos(x))) < (o.distinct ?? 1e-3)))) found.push(wrapped);
  }
  return found;
}

/** Yoshikawa manipulability √det(JJᵀ), the condition number, and the ellipsoid's axes. */
export function manipulability(m: Model, q: ArrayLike<number>, frame: Frame | string, rows: 'full' | 'linear' = 'full'): { w: number; condition: number; axes: { radius: number; dir: Float64Array }[] } {
  const f = typeof frame === 'string' ? frameOf(m, frame) : frame;
  let J = frameJacobian(m, kinematics(m, q), f);
  if (rows === 'linear') J = J.block(3, 0, 3, m.nv);
  const { w, V } = eigSym(J.mul(J.T)), s = svd(J).s;
  return { w: Math.sqrt(Math.max(0, w.reduce((a, b) => a * b, 1))), condition: s[0] / (s[s.length - 1] || Number.MIN_VALUE), axes: Array.from(w, (x, i) => ({ radius: Math.sqrt(Math.max(0, x)), dir: V.column(i) })) };
}
/** A null-space objective that pulls towards a posture. */
export const posture = (m: Model, qref: ArrayLike<number>, gain = 0.1) => (q: Float64Array): Float64Array => difference(m, q, qref).map((x) => gain * x);
/** Unit-wrench joint torques: tau = Jᵀ w. */
export const staticTorque = (J: Mat, wrench: ArrayLike<number>): Float64Array => J.tmulv(wrench);
/** Operational-space inertia (J M⁻¹ Jᵀ)⁻¹. */
export function operationalInertia(J: Mat, M: Mat): Mat {
  const Mi = new LU(M);
  return new LU(J.mul(Mi.solveMat(J.T))).solveMat(Mat.eye(J.r));
}
