/** Iterative LQR / DDP with an augmented Lagrangian for state and control constraints. */
import { Mat, cholesky, cholSolve, dot, maxAbs, numJac } from '../math/linalg.ts';

export interface OCP {
  nx: number; nu: number; N: number;
  step(x: Float64Array, u: Float64Array, k: number): ArrayLike<number>;
  fx?(x: Float64Array, u: Float64Array, k: number): Mat;
  fu?(x: Float64Array, u: Float64Array, k: number): Mat;
  /** Quadratic stage cost ½(x−xr)ᵀQ(x−xr) + ½uᵀRu and terminal ½(x−xr)ᵀQf(x−xr). */
  Q: Mat; R: Mat; Qf: Mat; xref: ArrayLike<number>;
  /** Inequalities c(x, u) <= 0 at every stage. */
  con?(x: Float64Array, u: Float64Array, k: number): ArrayLike<number>;
  /** Constraint Jacobians; numeric when absent. */
  conJac?(x: Float64Array, u: Float64Array, k: number): { cx: Mat; cu: Mat };
  /** Terminal equalities. */
  term?(x: Float64Array): ArrayLike<number>;
}
export interface IlqrResult { x: Float64Array[]; u: Float64Array[]; K: Mat[]; cost: number; violation: number; iterations: number; outer: number; costs: number[] }

const quad = (Q: Mat, e: ArrayLike<number>): number => 0.5 * dot(e, Q.mulv(e));

export function ilqr(p: OCP, x0: ArrayLike<number>, u0: ArrayLike<number>[], o: { maxIter?: number; outer?: number; tol?: number; conTol?: number; /** Initial penalty weight. */ rho?: number } = {}): IlqrResult {
  const { nx, nu, N } = p, tol = o.tol ?? 1e-8;
  let u = u0.map((v) => Float64Array.from(v));
  const roll = (us: Float64Array[]): Float64Array[] => { const xs = [Float64Array.from(x0)]; for (let k = 0; k < N; k++) xs.push(Float64Array.from(p.step(xs[k], us[k], k))); return xs; };
  let x = roll(u);
  const nc = p.con ? p.con(x[0], u[0], 0).length : 0, nt = p.term ? p.term(x[N]).length : 0;
  const lam = Array.from({ length: N }, () => new Float64Array(nc)), lt = new Float64Array(nt);
  let rho = o.rho ?? 1, total = 0, outer = 0;
  const costs: number[] = [];
  const base = (xs: Float64Array[], us: Float64Array[]): number => {
    let c = quad(p.Qf, xs[N].map((v, i) => v - p.xref[i]));
    for (let k = 0; k < N; k++) c += quad(p.Q, xs[k].map((v, i) => v - p.xref[i])) + quad(p.R, us[k]);
    return c;
  };
  const aug = (xs: Float64Array[], us: Float64Array[]): number => {
    let c = base(xs, us);
    if (p.con) for (let k = 0; k < N; k++) { const g = p.con(xs[k], us[k], k); for (let i = 0; i < nc; i++) { const m = Math.max(0, lam[k][i] + rho * g[i]); c += (m * m - lam[k][i] ** 2) / (2 * rho); } }
    if (p.term) { const g = p.term(xs[N]); for (let i = 0; i < nt; i++) c += lt[i] * g[i] + 0.5 * rho * g[i] * g[i]; }
    return c;
  };
  const violation = (xs: Float64Array[], us: Float64Array[]): number => {
    let v = 0;
    if (p.con) for (let k = 0; k < N; k++) for (const g of Array.from(p.con(xs[k], us[k], k))) v = Math.max(v, g);
    if (p.term) for (const g of Array.from(p.term(xs[N]))) v = Math.max(v, Math.abs(g));
    return v;
  };
  let K: Mat[] = [];
  for (outer = 0; outer < (nc || nt ? o.outer ?? 12 : 1); outer++) {
    let mu = 1e-6, J = aug(x, u);
    for (let it = 0; it < (o.maxIter ?? 100); it++, total++) {
      costs.push(J);
      const lin = u.map((uk, k) => ({ A: p.fx?.(x[k], uk, k) ?? numJac((v) => p.step(v, uk, k), x[k]), B: p.fu?.(x[k], uk, k) ?? numJac((v) => p.step(x[k], v, k), uk) }));
      let ks: Float64Array[] = [], Ks: Mat[] = [], dV = 0, good = false;
      for (let tries = 0; tries < 20 && !good; tries++) {
        good = true; ks = new Array<Float64Array>(N); Ks = new Array<Mat>(N); dV = 0;
        const eN = x[N].map((v, i) => v - p.xref[i]);
        let Vx: Float64Array = p.Qf.mulv(eN), Vxx = p.Qf.copy();
        if (p.term) {
          const g = p.term(x[N]), Jt = numJac((v) => (p.term as (a: Float64Array) => ArrayLike<number>)(v), x[N]), t = Jt.tmulv(Float64Array.from(g, (v, i) => lt[i] + rho * v));
          Vx = Vx.map((v, i) => v + t[i]); Vxx = Vxx.plus(Jt.T.mul(Jt), rho);
        }
        for (let k = N - 1; k >= 0 && good; k--) {
          const { A, B } = lin[k], e = x[k].map((v, i) => v - p.xref[i]), qx = p.Q.mulv(e), qu = p.R.mulv(u[k]), at = A.tmulv(Vx), bt = B.tmulv(Vx), VA = Vxx.mul(A), VB = Vxx.mul(B);
          let Qxx = p.Q.plus(A.T.mul(VA)), Quu = p.R.plus(B.T.mul(VB)), Qux = B.T.mul(VA);
          const Qx = qx.map((v, i) => v + at[i]), Qu = qu.map((v, i) => v + bt[i]);
          if (p.con) {
            const con = p.con, g = con(x[k], u[k], k), cj = p.conJac?.(x[k], u[k], k), Jx = cj?.cx ?? numJac((v) => con(v, u[k], k), x[k]), Ju = cj?.cu ?? numJac((v) => con(x[k], v, k), u[k]), act = Float64Array.from(g, (v, i) => Math.max(0, lam[k][i] + rho * v)), D = Mat.diag(act.map((a) => (a > 0 ? rho : 0)));
            const gx = Jx.tmulv(act), gu = Ju.tmulv(act);
            for (let i = 0; i < nx; i++) Qx[i] += gx[i];
            for (let i = 0; i < nu; i++) Qu[i] += gu[i];
            Qxx = Qxx.plus(Jx.T.mul(D).mul(Jx)); Quu = Quu.plus(Ju.T.mul(D).mul(Ju)); Qux = Qux.plus(Ju.T.mul(D).mul(Jx));
          }
          const L = cholesky(Quu.plus(Mat.eye(nu, mu)).sym());
          if (!L) { good = false; break; }
          const kf = cholSolve(L, Qu).map((v) => -v), Kf = new Mat(nu, nx);
          for (let j = 0; j < nx; j++) { const c = cholSolve(L, Qux.column(j)); for (let i = 0; i < nu; i++) Kf.set(i, j, -c[i]); }
          ks[k] = kf; Ks[k] = Kf;
          dV += dot(kf, Qu);
          const t = Quu.mulv(kf), a = Kf.tmulv(t), b = Kf.tmulv(Qu), c = Qux.tmulv(kf);
          Vx = Qx.map((v, i) => v + a[i] + b[i] + c[i]);
          const KQ = Kf.T.mul(Qux);
          Vxx = Qxx.plus(Kf.T.mul(Quu).mul(Kf)).plus(KQ).plus(KQ.T).sym();
        }
        if (!good) mu = Math.max(1e-6, mu * 10);
      }
      if (!good) break;
      K = Ks;
      let accepted = false;
      for (let a = 1; a > 1e-5; a *= 0.5) {
        const xs = [Float64Array.from(x0)], us: Float64Array[] = [];
        for (let k = 0; k < N; k++) {
          const dx = xs[k].map((v, i) => v - x[k][i]), fb = Ks[k].mulv(dx);
          us.push(u[k].map((v, i) => v + a * ks[k][i] + fb[i]));
          // a diverging rollout is rejected before the model sees huge states
          if (!(maxAbs(us[k]) < 1e8) || !(maxAbs(xs[k]) < 1e8)) break;
          xs.push(Float64Array.from(p.step(xs[k], us[k], k)));
        }
        if (xs.length <= N) continue;
        const Jn = aug(xs, us);
        if (Number.isFinite(Jn) && Jn < J + 1e-4 * a * Math.min(0, dV)) {
          const dec = J - Jn;
          x = xs; u = us as typeof u; J = Jn; accepted = true; mu = Math.max(1e-9, mu * 0.3);
          if (dec < tol * (1 + Math.abs(J))) it = 1e9;
          break;
        }
      }
      if (!accepted) { mu *= 10; if (mu > 1e8) break; }
    }
    if (!nc && !nt) break;
    if (violation(x, u) < (o.conTol ?? 1e-5)) { outer++; break; }
    if (p.con) for (let k = 0; k < N; k++) { const g = p.con(x[k], u[k], k); for (let i = 0; i < nc; i++) lam[k][i] = Math.max(0, lam[k][i] + rho * g[i]); }
    if (p.term) { const g = p.term(x[N]); for (let i = 0; i < nt; i++) lt[i] += rho * g[i]; }
    rho = Math.min(1e8, rho * 5);
  }
  return { x, u, K, cost: base(x, u), violation: violation(x, u), iterations: total, outer, costs };
}
