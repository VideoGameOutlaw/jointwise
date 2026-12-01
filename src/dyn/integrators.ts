/** Time stepping for unconstrained trees, including a scheme that conserves energy exactly. */
import { cholesky, cholSolve, dot, Mat, solve } from '../math/linalg.ts';
import { type Model, integrate } from '../model/model.ts';
import { aba, crba, dKinetic, energy, gravityTorque } from './dynamics.ts';

export interface State { q: Float64Array; v: Float64Array }
export type TorqueLaw = (q: Float64Array, v: Float64Array, t: number) => ArrayLike<number>;
export const zeroTorque = (m: Model): TorqueLaw => { const z = new Float64Array(m.nv); return () => z; };

function accel(m: Model, s: State, t: number, law: TorqueLaw): Float64Array {
  const tau = Float64Array.from(law(s.q, s.v, t));
  for (const b of m.bodies) for (let i = b.iv; i < b.iv + b.nv; i++) tau[i] -= b.damping * s.v[i];
  return aba(m, s.q, s.v, tau);
}
export function stepSymplectic(m: Model, s: State, h: number, law: TorqueLaw, t = 0): State {
  const a = accel(m, s, t, law), v = s.v.map((x, i) => x + h * a[i]);
  return { q: integrate(m, s.q, v, h), v };
}
/** Classical Runge-Kutta in the tangent space (no Lie-bracket correction, so the order drops on rotational joints). */
export function stepRK4(m: Model, s: State, h: number, law: TorqueLaw, t = 0): State {
  const at = (dv: Float64Array, da: Float64Array, c: number): State => ({ q: integrate(m, s.q, dv, c * h), v: s.v.map((x, i) => x + c * h * da[i]) });
  const a1 = accel(m, s, t, law), s2 = at(s.v, a1, 0.5);
  const a2 = accel(m, s2, t + h / 2, law), s3 = at(s2.v, a2, 0.5);
  const a3 = accel(m, s3, t + h / 2, law), s4 = at(s3.v, a3, 1);
  const a4 = accel(m, s4, t + h, law);
  const dv = s.v.map((x, i) => (x + 2 * s2.v[i] + 2 * s3.v[i] + s4.v[i]) / 6);
  return { q: integrate(m, s.q, dv, h), v: s.v.map((x, i) => x + (h * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i])) / 6) };
}

/**
 * Gonzalez discrete-gradient step in (q, p). Conserves total energy to solver tolerance for any step size that
 * converges. Only for models whose configuration is a vector space (revolute and prismatic joints).
 */
export function stepEnergyConserving(m: Model, s: State, h: number, tol = 1e-12): State {
  if (m.nq !== m.nv) throw new Error('the energy-conserving integrator needs revolute and prismatic joints only');
  const n = m.nv, p0 = crba(m, s.q).mulv(s.v), H0 = energy(m, s.q, s.v);
  const velOf = (q: Float64Array, p: Float64Array): Float64Array => {
    const L = cholesky(crba(m, q));
    if (!L) throw new Error('mass matrix is not positive definite');
    return cholSolve(L, p);
  };
  const guess = stepSymplectic(m, s, h, zeroTorque(m));
  const z = new Float64Array(2 * n);
  z.set(guess.q, 0); z.set(crba(m, guess.q).mulv(guess.v), n);
  const residual = (x: Float64Array): Float64Array => {
    const q1 = x.slice(0, n), p1 = x.slice(n);
    const qm = q1.map((y, i) => 0.5 * (y + s.q[i])), pm = p1.map((y, i) => 0.5 * (y + p0[i])), vm = velOf(qm, pm);
    const gq = gravityTorque(m, qm), dk = dKinetic(m, qm, vm);
    const dH = new Float64Array(2 * n), d = new Float64Array(2 * n);
    // dT/dq at fixed p is minus dT/dq at fixed v
    for (let i = 0; i < n; i++) { dH[i] = gq[i] - dk[i]; dH[n + i] = vm[i]; d[i] = q1[i] - s.q[i]; d[n + i] = p1[i] - p0[i]; }
    const dd = dot(d, d), H1 = energy(m, q1, velOf(q1, p1));
    if (dd > 1e-28) { const k = (H1 - H0 - dot(dH, d)) / dd; for (let i = 0; i < 2 * n; i++) dH[i] += k * d[i]; }
    const r = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) { r[i] = d[i] - h * dH[n + i]; r[n + i] = d[n + i] + h * dH[i]; }
    return r;
  };
  let r = residual(z);
  for (let it = 0; it < 30; it++) {
    let e = 0;
    for (const x of r) e = Math.max(e, Math.abs(x));
    if (e < tol) break;
    const J = new Mat(2 * n, 2 * n);
    for (let j = 0; j < 2 * n; j++) {
      const x0 = z[j], d = 1e-7 * Math.max(1, Math.abs(x0));
      z[j] = x0 + d; const rp = residual(z); z[j] = x0;
      for (let i = 0; i < 2 * n; i++) J.set(i, j, (rp[i] - r[i]) / d);
    }
    const dx = solve(J, r);
    for (let i = 0; i < 2 * n; i++) z[i] -= dx[i];
    const rn = residual(z);
    let en = 0;
    for (const x of rn) en = Math.max(en, Math.abs(x));
    r = rn;
    if (en >= e && e < 1e-9) break;
  }
  const q = z.slice(0, n);
  return { q, v: velOf(q, z.slice(n)) };
}
