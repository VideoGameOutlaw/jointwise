/** Model predictive control, computed torque, impedance, and control-barrier safety filters. */
import { Mat, dot, norm } from '../math/linalg.ts';
import { type Pose, pmul } from '../math/lie.ts';
import { type Frame, type Model, difference, poseError } from '../model/model.ts';
import { biasForce, frameJacobian, kinematics, rnea } from '../dyn/dynamics.ts';
import { solveQP, type QPResult } from '../opt/qp.ts';
import type { Scene } from '../plan/scene.ts';

export interface MpcProblem { A: Mat; B: Mat; Q: Mat; R: Mat; Qf: Mat; N: number; uLo?: number[]; uHi?: number[]; xLo?: number[]; xHi?: number[] }
export interface MpcResult { u: number[][]; x: number[][]; status: QPResult['status']; iterations: number }
/** Condensed linear MPC: states are eliminated, so the QP has only inputs. */
export function mpc(p: MpcProblem, x0: ArrayLike<number>): MpcResult {
  const nx = p.A.r, nu = p.B.c, N = p.N, S = new Mat(nx * N, nu * N), T = new Mat(nx * N, nx);
  let Ak = p.A;
  for (let k = 0; k < N; k++) { T.setBlock(k * nx, 0, Ak); Ak = Ak.mul(p.A); }
  let Aj = p.B;
  for (let d = 0; d < N; d++) { for (let k = d; k < N; k++) S.setBlock(k * nx, (k - d) * nu, Aj); Aj = p.A.mul(Aj); }
  const W = new Mat(nx * N, nx * N), Rb = new Mat(nu * N, nu * N);
  for (let k = 0; k < N; k++) { W.setBlock(k * nx, k * nx, k === N - 1 ? p.Qf : p.Q); Rb.setBlock(k * nu, k * nu, p.R); }
  const WS = W.mul(S), H = S.T.mul(WS).plus(Rb).sym(), free = T.mulv(x0), q = WS.tmulv(free), G: Float64Array[] = [], h: number[] = [];
  const lim = (row: Float64Array, hi: number | undefined, lo: number | undefined, off: number): void => {
    if (hi !== undefined && Number.isFinite(hi)) { G.push(row); h.push(hi - off); }
    if (lo !== undefined && Number.isFinite(lo)) { G.push(row.map((v) => -v)); h.push(off - lo); }
  };
  for (let i = 0; i < nu * N; i++) { const e = new Float64Array(nu * N); e[i] = 1; lim(e, p.uHi?.[i % nu], p.uLo?.[i % nu], 0); }
  if (p.xLo || p.xHi) for (let i = 0; i < nx * N; i++) lim(S.row(i), p.xHi?.[i % nx], p.xLo?.[i % nx], free[i]);
  const r = solveQP({ P: H, q, G: G.length ? Mat.rows(G) : undefined, h }), X = S.mulv(r.x).map((v, i) => v + free[i]);
  return {
    u: Array.from({ length: N }, (_, k) => [...r.x.subarray(k * nu, (k + 1) * nu)]), x: Array.from({ length: N }, (_, k) => [...X.subarray(k * nx, (k + 1) * nx)]),
    status: r.status, iterations: r.iterations,
  };
}

export interface Gains { kp: number; kd: number }
/** Computed torque: feedback linearisation through inverse dynamics. */
export function computedTorque(m: Model, q: ArrayLike<number>, v: ArrayLike<number>, qd: ArrayLike<number>, vd: ArrayLike<number>, ad: ArrayLike<number>, g: Gains): Float64Array {
  const e = difference(m, q, qd);
  return rnea(m, q, v, e.map((x, i) => ad[i] + g.kp * x + g.kd * (vd[i] - v[i])));
}
/** Cartesian impedance with gravity and Coriolis compensation: the tool behaves like a spring-damper to the target. */
export function impedance(m: Model, q: ArrayLike<number>, v: ArrayLike<number>, f: Frame, target: Pose, K: ArrayLike<number>, D: ArrayLike<number>): Float64Array {
  const k = kinematics(m, q, v), J = frameJacobian(m, k, f), e = poseError(pmul(k.X[f.body], f.pose), target), tw = J.mulv(v);
  const jt = J.tmulv(e.map((x, i) => K[i] * x - D[i] * tw[i])), h = biasForce(m, q, v);
  return h.map((x, i) => x + jt[i]);
}

/** One affine barrier condition a·u + b >= 0. */
export interface Barrier { a: ArrayLike<number>; b: number }
export interface FilterResult { u: Float64Array; active: boolean; ok: boolean }
/** Smallest change to the desired input that satisfies every barrier condition and input bound. */
export function safetyFilter(uDes: ArrayLike<number>, barriers: Barrier[], bound?: ArrayLike<number>): FilterResult {
  const n = uDes.length, G: Float64Array[] = barriers.map((c) => Float64Array.from(c.a, (x) => -x)), h = barriers.map((c) => c.b);
  if (bound) for (let i = 0; i < n; i++) for (const s of [1, -1]) { const r = new Float64Array(n); r[i] = s; G.push(r); h.push(bound[i]); }
  if (barriers.every((c) => dot(c.a, uDes) + c.b >= 0) && (!bound || Array.from(uDes).every((x, i) => Math.abs(x) <= bound[i]))) return { u: Float64Array.from(uDes), active: false, ok: true };
  const r = solveQP({ P: Mat.eye(n), q: Float64Array.from(uDes, (x) => -x), G: Mat.rows(G), h });
  return { u: r.x, active: true, ok: r.status === 'optimal' };
}
/** Velocity barrier that keeps an arm's clearance above a margin: d' >= −α(d − margin). The gradient is a central difference. */
export function clearanceBarrier(scene: Scene, q: ArrayLike<number>, alpha: number, margin: number): Barrier {
  const x = Float64Array.from(q), d = scene.clearance(x), g = new Float64Array(x.length), h = 1e-5;
  for (let i = 0; i < x.length; i++) { const x0 = x[i]; x[i] = x0 + h; const a = scene.clearance(x); x[i] = x0 - h; g[i] = (a - scene.clearance(x)) / (2 * h); x[i] = x0; }
  return { a: g, b: alpha * (d - margin) };
}
/** Second-order barrier for a point mass with acceleration input: exponential condition on h = |p − c|² − r². */
export function ballBarrier(p: ArrayLike<number>, v: ArrayLike<number>, c: ArrayLike<number>, r: number, k1: number, k2: number): Barrier {
  const d = Float64Array.from(p, (x, i) => x - c[i]), h = dot(d, d) - r * r, hd = 2 * dot(d, v);
  return { a: d.map((x) => 2 * x), b: 2 * norm(v) ** 2 + (k1 + k2) * hd + k1 * k2 * h };
}
