/** IMU preintegration on the manifold (Forster et al.), with bias Jacobians and covariance. */
import { Mat } from '../math/linalg.ts';
import { type R3, type V3, JrSO3, add3, expSO3, I3, logSO3, r3mat, rmul, rot, rotT, rT, skew, sub3 } from '../math/lie.ts';
import type { NavState } from './filters.ts';

export class Preintegrated {
  dR: R3 = I3();
  dv: V3 = [0, 0, 0];
  dp: V3 = [0, 0, 0];
  dt = 0;
  /** Covariance of [rotation, velocity, position]. */
  cov = new Mat(9, 9);
  JRg = new Mat(3, 3); Jvg = new Mat(3, 3); Jva = new Mat(3, 3); Jpg = new Mat(3, 3); Jpa = new Mat(3, 3);
  readonly bg: V3;
  readonly ba: V3;
  private readonly sg: number;
  private readonly sa: number;
  /** Bias at which to linearise, and continuous-time white-noise densities. */
  constructor(bg: V3 = [0, 0, 0], ba: V3 = [0, 0, 0], gyroNoise = 0, accelNoise = 0) { this.bg = bg; this.ba = ba; this.sg = gyroNoise; this.sa = accelNoise; }
  add(gyro: V3, accel: V3, dt: number): void {
    const w = sub3(gyro, this.bg), a = sub3(accel, this.ba), th: V3 = [w[0] * dt, w[1] * dt, w[2] * dt], E = expSO3(th), Jr = r3mat(JrSO3(th)), R = r3mat(this.dR), RaX = r3mat(rmul(this.dR, skew(a)));
    const F = Mat.eye(9), G = new Mat(9, 6);
    F.setBlock(0, 0, r3mat(rT(E))); F.setBlock(3, 0, RaX.scale(-dt)); F.setBlock(6, 0, RaX.scale(-0.5 * dt * dt)); F.setBlock(6, 3, Mat.eye(3, dt));
    G.setBlock(0, 0, Jr.scale(dt)); G.setBlock(3, 3, R.scale(dt)); G.setBlock(6, 3, R.scale(0.5 * dt * dt));
    const q = [...new Array<number>(3).fill(this.sg ** 2 / dt), ...new Array<number>(3).fill(this.sa ** 2 / dt)];
    this.cov = F.mul(this.cov).mul(F.T).plus(G.mul(Mat.diag(q)).mul(G.T)).sym();
    this.Jpg = this.Jpg.plus(this.Jvg, dt).plus(RaX.mul(this.JRg), -0.5 * dt * dt);
    this.Jpa = this.Jpa.plus(this.Jva, dt).plus(R, -0.5 * dt * dt);
    this.Jvg = this.Jvg.plus(RaX.mul(this.JRg), -dt);
    this.Jva = this.Jva.plus(R, -dt);
    this.JRg = r3mat(rT(E)).mul(this.JRg).plus(Jr, -dt);
    const acc = rot(this.dR, a);
    for (let k = 0; k < 3; k++) { this.dp[k] += this.dv[k] * dt + 0.5 * acc[k] * dt * dt; this.dv[k] += acc[k] * dt; }
    this.dR = rmul(this.dR, E);
    this.dt += dt;
  }
  /** Increments corrected to first order for a change of bias. */
  corrected(bg: V3, ba: V3): { dR: R3; dv: V3; dp: V3 } {
    const g = sub3(bg, this.bg), a = sub3(ba, this.ba), t = (A: Mat, v: V3): V3 => A.mulv(v) as unknown as V3;
    return { dR: rmul(this.dR, expSO3(this.JRg.mulv(g))), dv: add3(add3(this.dv, t(this.Jvg, g)), t(this.Jva, a)), dp: add3(add3(this.dp, t(this.Jpg, g)), t(this.Jpa, a)) };
  }
  predict(x: NavState, g: V3 = [0, 0, -9.81]): NavState {
    const c = this.corrected(x.bg, x.ba), T = this.dt, v = rot(x.R, c.dv), p = rot(x.R, c.dp);
    return { R: rmul(x.R, c.dR), v: [x.v[0] + g[0] * T + v[0], x.v[1] + g[1] * T + v[1], x.v[2] + g[2] * T + v[2]], p: [0, 1, 2].map((k) => x.p[k] + x.v[k] * T + 0.5 * g[k] * T * T + p[k]) as V3, bg: x.bg, ba: x.ba };
  }
  /** Residual [rotation, velocity, position] between two states. */
  residual(a: NavState, b: NavState, g: V3 = [0, 0, -9.81]): number[] {
    const c = this.corrected(a.bg, a.ba), T = this.dt;
    const dv = rotT(a.R, [0, 1, 2].map((k) => b.v[k] - a.v[k] - g[k] * T) as V3), dp = rotT(a.R, [0, 1, 2].map((k) => b.p[k] - a.p[k] - a.v[k] * T - 0.5 * g[k] * T * T) as V3);
    return [...logSO3(rmul(rT(c.dR), rmul(rT(a.R), b.R))), ...sub3(dv, c.dv), ...sub3(dp, c.dp)];
  }
}
