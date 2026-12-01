/** Kalman filters on manifolds (EKF and UKF), a particle filter, and an inertial error-state filter. */
import { Mat, LU, cholesky, dot, numJac, spdInverse } from '../math/linalg.ts';
import { type P2, type Pose, type R3, type V3, JrSO3, add3, between2, expSO3, logSE3, expSE3, logSO3, mul2, pinvert, pmul, r3mat, rmul, rot, rT, skew, sub3, wrap } from '../math/lie.ts';
import type { Rng } from '../math/rng.ts';

/** A state space with tangent coordinates: plus(minus(a, b), b) = a. */
export interface Manifold<X> { dim: number; plus(x: X, d: ArrayLike<number>): X; minus(a: X, b: X): Float64Array }
export const vecSpace = (dim: number): Manifold<Float64Array> => ({ dim, plus: (x, d) => x.map((v, i) => v + d[i]), minus: (a, b) => a.map((v, i) => v - b[i]) });
export const so3: Manifold<R3> = { dim: 3, plus: (x, d) => rmul(x, expSO3(d)), minus: (a, b) => Float64Array.from(logSO3(rmul(rT(b), a))) };
export const se3: Manifold<Pose> = { dim: 6, plus: (x, d) => pmul(x, expSE3(d)), minus: (a, b) => Float64Array.from(logSE3(pmul(pinvert(b), a))) };
export const se2: Manifold<P2> = { dim: 3, plus: (x, d) => mul2(x, [d[0], d[1], d[2]]), minus: (a, b) => Float64Array.from(between2(b, a)) };

export interface Belief<X> { x: X; P: Mat }
export interface UpdateInfo { nis: number; innovation: Float64Array; S: Mat }

/** Extended Kalman filter with error in the tangent space. Jacobians are numeric unless supplied. */
export function ekfPredict<X>(M: Manifold<X>, b: Belief<X>, f: (x: X) => X, Q: Mat, F?: Mat): Belief<X> {
  const x1 = f(b.x), J = F ?? numJac((d) => M.minus(f(M.plus(b.x, d)), x1), new Float64Array(M.dim));
  return { x: x1, P: J.mul(b.P).mul(J.T).plus(Q).sym() };
}
export function ekfUpdate<X>(M: Manifold<X>, b: Belief<X>, h: (x: X) => ArrayLike<number>, z: ArrayLike<number>, R: Mat, H?: Mat): Belief<X> & UpdateInfo {
  const J = H ?? numJac((d) => h(M.plus(b.x, d)), new Float64Array(M.dim)), y0 = h(b.x), r = Float64Array.from(z, (v, i) => v - y0[i]);
  const PHt = b.P.mul(J.T), S = J.mul(PHt).plus(R).sym(), Si = spdInverse(S), K = PHt.mul(Si), I = Mat.eye(M.dim).minus(K.mul(J));
  return { x: M.plus(b.x, K.mulv(r)), P: I.mul(b.P).mul(I.T).plus(K.mul(R).mul(K.T)).sym(), nis: dot(r, Si.mulv(r)), innovation: r, S };
}

function sigma<X>(M: Manifold<X>, b: Belief<X>, kappa: number): { pts: X[]; w: number[] } {
  const n = M.dim, L = cholesky(b.P.plus(Mat.eye(n, 1e-15)).sym());
  if (!L) throw new Error('covariance is not positive definite');
  const s = Math.sqrt(n + kappa), pts = [b.x], w = [kappa / (n + kappa)];
  for (let j = 0; j < n; j++) { const c = L.column(j).map((v) => v * s); pts.push(M.plus(b.x, c), M.plus(b.x, c.map((v) => -v))); w.push(0.5 / (n + kappa), 0.5 / (n + kappa)); }
  return { pts, w };
}
/** Weighted mean on the manifold by Gauss-Newton. */
export function manifoldMean<X>(M: Manifold<X>, pts: X[], w: number[]): X {
  let m = pts[0];
  for (let it = 0; it < 20; it++) {
    const d = new Float64Array(M.dim);
    pts.forEach((p, i) => { const e = M.minus(p, m); for (let k = 0; k < M.dim; k++) d[k] += w[i] * e[k]; });
    m = M.plus(m, d);
    if (Math.hypot(...d) < 1e-11) break;
  }
  return m;
}
export function ukfPredict<X>(M: Manifold<X>, b: Belief<X>, f: (x: X) => X, Q: Mat, kappa = 1): Belief<X> {
  const s = sigma(M, b, kappa), y = s.pts.map(f), m = manifoldMean(M, y, s.w), P = Q.copy();
  y.forEach((p, i) => { const e = M.minus(p, m); for (let a = 0; a < M.dim; a++) for (let c = 0; c < M.dim; c++) P.add(a, c, s.w[i] * e[a] * e[c]); });
  return { x: m, P: P.sym() };
}
export function ukfUpdate<X>(M: Manifold<X>, b: Belief<X>, h: (x: X) => ArrayLike<number>, z: ArrayLike<number>, R: Mat, kappa = 1): Belief<X> & UpdateInfo {
  const s = sigma(M, b, kappa), Y = s.pts.map((p) => Float64Array.from(h(p))), nz = Y[0].length, zm = new Float64Array(nz);
  Y.forEach((y, i) => y.forEach((v, k) => { zm[k] += s.w[i] * v; }));
  const S = R.copy(), C = new Mat(M.dim, nz);
  Y.forEach((y, i) => { const e = M.minus(s.pts[i], b.x); for (let a = 0; a < nz; a++) { for (let c = 0; c < nz; c++) S.add(a, c, s.w[i] * (y[a] - zm[a]) * (y[c] - zm[c])); for (let k = 0; k < M.dim; k++) C.add(k, a, s.w[i] * e[k] * (y[a] - zm[a])); } });
  const Si = spdInverse(S.sym()), K = C.mul(Si), r = Float64Array.from(z, (v, i) => v - zm[i]);
  return { x: M.plus(b.x, K.mulv(r)), P: b.P.minus(K.mul(S).mul(K.T)).sym(), nis: dot(r, Si.mulv(r)), innovation: r, S };
}
export function nees<X>(M: Manifold<X>, b: Belief<X>, truth: X): number {
  const e = M.minus(truth, b.x);
  return dot(e, new LU(b.P).solve(e));
}

/** Particle filter over SE(2) with low-variance resampling when the effective sample size drops. */
export class ParticleFilter {
  x: P2[];
  w: Float64Array;
  private readonly rng: Rng;
  constructor(rng: Rng, n: number, init: (r: Rng) => P2) {
    this.rng = rng;
    this.x = Array.from({ length: n }, () => init(rng));
    this.w = new Float64Array(n).fill(1 / n);
  }
  predict(u: P2, sd: [number, number, number]): void {
    this.x = this.x.map((p) => mul2(p, [u[0] + sd[0] * this.rng.normal(), u[1] + sd[1] * this.rng.normal(), u[2] + sd[2] * this.rng.normal()]));
  }
  update(logLik: (p: P2) => number): void {
    const l = this.x.map((p, i) => Math.log(this.w[i] + 1e-300) + logLik(p)), m = l.reduce((a, b) => Math.max(a, b), -Infinity);
    let s = 0;
    l.forEach((v, i) => { this.w[i] = Math.exp(v - m); s += this.w[i]; });
    for (let i = 0; i < this.w.length; i++) this.w[i] /= s;
    if (this.effective() < 0.5 * this.x.length) this.resample();
  }
  effective(): number { let s = 0; for (const v of this.w) s += v * v; return 1 / s; }
  resample(): void {
    const n = this.x.length, r = this.rng.next() / n, o: P2[] = [];
    let c = this.w[0], i = 0;
    for (let k = 0; k < n; k++) { const u = r + k / n; while (u > c && i < n - 1) c += this.w[++i]; o.push([...this.x[i]] as P2); }
    this.x = o; this.w.fill(1 / n);
  }
  mean(): P2 {
    let x = 0, y = 0, c = 0, s = 0;
    this.x.forEach((p, i) => { x += this.w[i] * p[0]; y += this.w[i] * p[1]; c += this.w[i] * Math.cos(p[2]); s += this.w[i] * Math.sin(p[2]); });
    return [x, y, wrap(Math.atan2(s, c))];
  }
}

export interface NavState { R: R3; v: V3; p: V3; bg: V3; ba: V3 }
export interface ImuNoise { gyro: number; accel: number; gyroWalk: number; accelWalk: number }
/** Error-state layout: [rotation (body), velocity, position, gyro bias, accel bias]. */
export const navManifold: Manifold<NavState> = {
  dim: 15,
  plus: (x, d) => ({ R: rmul(x.R, expSO3([d[0], d[1], d[2]])), v: add3(x.v, [d[3], d[4], d[5]]), p: add3(x.p, [d[6], d[7], d[8]]), bg: add3(x.bg, [d[9], d[10], d[11]]), ba: add3(x.ba, [d[12], d[13], d[14]]) }),
  minus: (a, b) => Float64Array.from([...logSO3(rmul(rT(b.R), a.R)), ...sub3(a.v, b.v), ...sub3(a.p, b.p), ...sub3(a.bg, b.bg), ...sub3(a.ba, b.ba)]),
};
export function navStep(x: NavState, gyro: V3, accel: V3, dt: number, g: V3 = [0, 0, -9.81]): NavState {
  const w = sub3(gyro, x.bg), a = add3(rot(x.R, sub3(accel, x.ba)), g);
  return { R: rmul(x.R, expSO3([w[0] * dt, w[1] * dt, w[2] * dt])), v: add3(x.v, [a[0] * dt, a[1] * dt, a[2] * dt]), p: [x.p[0] + x.v[0] * dt + 0.5 * a[0] * dt * dt, x.p[1] + x.v[1] * dt + 0.5 * a[1] * dt * dt, x.p[2] + x.v[2] * dt + 0.5 * a[2] * dt * dt], bg: x.bg, ba: x.ba };
}
/** Inertial prediction with the exact discrete error Jacobian of `navStep`. Noise densities are continuous-time. */
export function imuPredict(b: Belief<NavState>, gyro: V3, accel: V3, dt: number, n: ImuNoise): Belief<NavState> {
  const x1 = navStep(b.x, gyro, accel, dt), F = Mat.eye(15), w = sub3(gyro, b.x.bg), a = sub3(accel, b.x.ba), th: V3 = [w[0] * dt, w[1] * dt, w[2] * dt];
  const Ra = r3mat(rmul(b.x.R, skew(a))), R = r3mat(b.x.R);
  F.setBlock(0, 0, r3mat(rT(expSO3(th)))); F.setBlock(0, 9, r3mat(JrSO3(th)).scale(-dt));
  F.setBlock(3, 0, Ra.scale(-dt)); F.setBlock(3, 12, R.scale(-dt));
  F.setBlock(6, 0, Ra.scale(-0.5 * dt * dt)); F.setBlock(6, 3, Mat.eye(3, dt)); F.setBlock(6, 12, R.scale(-0.5 * dt * dt));
  const G = new Mat(15, 12);
  G.setBlock(0, 0, F.block(0, 9, 3, 3)); G.setBlock(3, 3, F.block(3, 12, 3, 3)); G.setBlock(6, 3, F.block(6, 12, 3, 3)); G.setBlock(9, 6, Mat.eye(3, dt)); G.setBlock(12, 9, Mat.eye(3, dt));
  const s = [n.gyro, n.accel, n.gyroWalk, n.accelWalk].flatMap((v) => [v * v / dt, v * v / dt, v * v / dt]);
  return { x: x1, P: F.mul(b.P).mul(F.T).plus(G.mul(Mat.diag(s)).mul(G.T)).sym() };
}
