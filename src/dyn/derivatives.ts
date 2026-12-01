/**
 * Closed-form first derivatives of inverse and forward dynamics, after Singh, Russo and Wensing (2022).
 * Derivatives are with respect to the right tangent of the configuration manifold.
 */
import { Mat, spdInverse } from '../math/linalg.ts';
import type { Model } from '../model/model.ts';
import { type S6, aba, crba, crossF, crossM, dot6, inertias, kinematics, mat6v } from './dynamics.ts';

/** B(I, v) = ½ [ v×* I − I v× + (I v) ×̄* ], as a 6x6. */
function bMatrix(I: Float64Array, v: S6): Float64Array {
  const B = new Float64Array(36), e = new Float64Array(6), h = mat6v(I, v);
  for (let j = 0; j < 6; j++) {
    e.fill(0); e[j] = 1;
    const a = crossF(v, mat6v(I, e)), b = mat6v(I, crossM(v, e)), c = crossF(e, h);
    for (let i = 0; i < 6; i++) B[i * 6 + j] = 0.5 * (a[i] - b[i] + c[i]);
  }
  return B;
}

export interface IDDerivatives { tau: Float64Array; dq: Mat; dqd: Mat }

export function rneaDerivatives(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>, qdd: ArrayLike<number>): IDDerivatives {
  const k = kinematics(m, q, qd), I = inertias(m, k.X), N = m.bodies.length;
  const a: S6[] = [], f: S6[] = [], B: Float64Array[] = [], psid: S6[] = [], psidd: S6[] = [], Sd: S6[] = [];
  const dq = new Mat(m.nv, m.nv), dqd = new Mat(m.nv, m.nv), tau = new Float64Array(m.nv);
  const zero = new Float64Array(6), a0 = Float64Array.from([0, 0, 0, -m.gravity[0], -m.gravity[1], -m.gravity[2]]);
  for (let i = 0; i < N; i++) {
    const b = m.bodies[i], vp = b.parent < 0 ? zero : k.v[b.parent], ap = b.parent < 0 ? a0 : a[b.parent], ai = ap.slice();
    for (let s = b.iv; s < b.iv + b.nv; s++) {
      const S = k.S[s], sd = crossM(k.v[i], S), pd = crossM(vp, S), x = crossM(ap, S), y = crossM(vp, pd);
      Sd[s] = sd; psid[s] = pd;
      psidd[s] = Float64Array.from(x, (z, t) => z + y[t]);
      for (let t = 0; t < 6; t++) ai[t] += S[t] * qdd[s] + sd[t] * qd[s];
    }
    a.push(ai);
    const Ia = mat6v(I[i], ai), g = crossF(k.v[i], mat6v(I[i], k.v[i]));
    f.push(Float64Array.from(Ia, (z, t) => z + g[t]));
    B.push(bMatrix(I[i], k.v[i]));
  }
  for (let i = N - 1; i >= 0; i--) {
    const b = m.bodies[i];
    for (let s = b.iv; s < b.iv + b.nv; s++) {
      const S = k.S[s], IS = mat6v(I[i], S), Bp = mat6v(B[i], psid[s]), BS = mat6v(B[i], S);
      const Ip = mat6v(I[i], psidd[s]), sv = Float64Array.from(psid[s], (z, t) => z + Sd[s][t]), Iv = mat6v(I[i], sv), Sf = crossF(S, f[i]);
      tau[s] = dot6(S, f[i]);
      const BT = new Float64Array(6);
      for (let x = 0; x < 6; x++) for (let y = 0; y < 6; y++) BT[y] += B[i][x * 6 + y] * S[x];
      const colQ = Float64Array.from(Bp, (z, t) => 2 * z + Ip[t] + Sf[t]), colV = Float64Array.from(BS, (z, t) => 2 * z + Iv[t]);
      for (let j = i; j >= 0; j = m.bodies[j].parent) {
        const bj = m.bodies[j];
        for (let t = bj.iv; t < bj.iv + bj.nv; t++) {
          dq.set(s, t, 2 * dot6(BT, psid[t]) + dot6(IS, psidd[t]));
          dqd.set(s, t, 2 * dot6(BT, k.S[t]) + dot6(IS, Sd[t]) + dot6(IS, psid[t]));
          if (j !== i) { dq.set(t, s, dot6(k.S[t], colQ)); dqd.set(t, s, dot6(k.S[t], colV)); }
        }
      }
    }
    if (b.parent >= 0) {
      for (let x = 0; x < 36; x++) { I[b.parent][x] += I[i][x]; B[b.parent][x] += B[i][x]; }
      for (let x = 0; x < 6; x++) f[b.parent][x] += f[i][x];
    }
  }
  return { tau, dq, dqd };
}

export interface FDDerivatives { qdd: Float64Array; dq: Mat; dqd: Mat; dtau: Mat }

export function abaDerivatives(m: Model, q: ArrayLike<number>, qd: ArrayLike<number>, tau: ArrayLike<number>): FDDerivatives {
  const qdd = aba(m, q, qd, tau), id = rneaDerivatives(m, q, qd, qdd), Mi = spdInverse(crba(m, q));
  return { qdd, dq: Mi.mul(id.dq).scale(-1), dqd: Mi.mul(id.dqd).scale(-1), dtau: Mi };
}
