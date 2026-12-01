/** Sequential quadratic programming with an l1 merit function and second-order correction, and direct collocation. */
import { Mat, dot, maxAbs, numJac } from '../math/linalg.ts';
import { solveQP } from './qp.ts';

export interface NLP {
  n: number;
  f(x: Float64Array): number;
  grad?(x: Float64Array): ArrayLike<number>;
  /** Equality constraints, = 0. */
  ceq?(x: Float64Array): ArrayLike<number>;
  jeq?(x: Float64Array): Mat;
  /** Inequality constraints, <= 0. */
  cin?(x: Float64Array): ArrayLike<number>;
  jin?(x: Float64Array): Mat;
  lo?: ArrayLike<number>;
  hi?: ArrayLike<number>;
  /** Constant positive semidefinite Hessian model; damped BFGS is used when absent. */
  hess?: Mat;
}
export interface NLPResult { x: Float64Array; f: number; violation: number; kkt: number; iterations: number; ok: boolean }

export function sqp(p: NLP, x0: ArrayLike<number>, o: { maxIter?: number; tol?: number; feasTol?: number } = {}): NLPResult {
  const { n } = p, tol = o.tol ?? 1e-6, ftol = o.feasTol ?? 1e-7, none = new Float64Array(0);
  let x: Float64Array = Float64Array.from(x0);
  if (p.lo) x = x.map((v, i) => Math.max(p.lo![i], v));
  if (p.hi) x = x.map((v, i) => Math.min(p.hi![i], v));
  const grad = (y: Float64Array): Float64Array => (p.grad ? Float64Array.from(p.grad(y)) : numJac((v) => [p.f(v)], y).row(0));
  const ce = (y: Float64Array): Float64Array => (p.ceq ? Float64Array.from(p.ceq(y)) : none), ci = (y: Float64Array): Float64Array => (p.cin ? Float64Array.from(p.cin(y)) : none);
  const je = (y: Float64Array): Mat => (p.ceq ? p.jeq?.(y) ?? numJac((v) => ce(v), y) : new Mat(0, n)), ji = (y: Float64Array): Mat => (p.cin ? p.jin?.(y) ?? numJac((v) => ci(v), y) : new Mat(0, n));
  let B = p.hess ?? Mat.eye(n), nu = 1, it = 0, kkt = Infinity;
  const viol = (e: Float64Array, c: Float64Array): number => { let v = 0; for (const a of e) v += Math.abs(a); for (const a of c) v += Math.max(0, a); return v; };
  const bounds: { i: number; s: 1 | -1 }[] = [];
  for (let i = 0; i < n; i++) { if (p.hi && Number.isFinite(p.hi[i])) bounds.push({ i, s: 1 }); if (p.lo && Number.isFinite(p.lo[i])) bounds.push({ i, s: -1 }); }
  for (; it < (o.maxIter ?? 100); it++) {
    const g = grad(x), e = ce(x), c = ci(x), Je = je(x), Ji = ji(x), G = new Mat(Ji.r + bounds.length, n), h = new Float64Array(G.r);
    G.setBlock(0, 0, Ji);
    c.forEach((v, i) => { h[i] = -v; });
    bounds.forEach((b, k) => { G.set(Ji.r + k, b.i, b.s); h[Ji.r + k] = b.s > 0 ? p.hi![b.i] - x[b.i] : x[b.i] - p.lo![b.i]; });
    let H = B;
    let r = solveQP({ P: H, q: g, A: Je, b: e.map((v) => -v), G, h }, { tol: 1e-9 });
    if (r.status === 'infeasible' || !r.x.every(Number.isFinite)) {
      // elastic step: minimise linearised violation with a proximal term
      const pen = 1e3 * (1 + maxAbs(g));
      H = B.plus(Je.T.mul(Je), pen).plus(Mat.eye(n, 1e-3 * pen));
      const q = Je.tmulv(e).map((v, i) => g[i] + pen * v);
      const Gb = G.block(Ji.r, 0, bounds.length, n);
      r = solveQP({ P: H, q, G: Gb, h: h.slice(Ji.r) }, { tol: 1e-8 });
      r = { ...r, y: new Float64Array(Je.r), z: Float64Array.from([...new Float64Array(Ji.r), ...r.z]) };
      if (!r.x.every(Number.isFinite)) break;
    }
    const d = r.x, v0 = viol(e, c);
    const Lg = g.slice(), ay = Je.tmulv(r.y), gz = G.tmulv(r.z);
    for (let i = 0; i < n; i++) Lg[i] += ay[i] + gz[i];
    kkt = maxAbs(Lg);
    const maxV = Math.max(maxAbs(e), ...c, 0);
    if (maxV < ftol && (maxAbs(d) < tol * (1 + maxAbs(x)) || Math.abs(dot(g, d)) < tol * 1e-3 * (1 + Math.abs(p.f(x))) * (1 + maxAbs(d)) && maxAbs(d) < 1e-3)) break;
    nu = Math.max(nu, 1.2 * Math.max(maxAbs(r.y), maxAbs(r.z.subarray(0, Ji.r))));
    const merit = (y: Float64Array): number => p.f(y) + nu * viol(ce(y), ci(y));
    const m0 = p.f(x) + nu * v0, slope = dot(g, d) - nu * v0;
    let a = 1, xn = x, ok = false;
    for (let k = 0; k < 25; k++, a *= 0.5) {
      xn = x.map((v, i) => v + a * d[i]);
      if (merit(xn) <= m0 + 1e-4 * a * Math.min(slope, 0) + 1e-13 * Math.abs(m0)) { ok = true; break; }
      if (k === 0 && Je.r) {
        const AAt = Je.mul(Je.T); for (let i = 0; i < AAt.r; i++) AAt.add(i, i, 1e-10 * (1 + AAt.maxAbs()));
        const corr = Je.tmulv(solveQP({ P: AAt, q: ce(xn).map((v) => -v) }).x), xs = xn.map((v, i) => Math.min(p.hi?.[i] ?? Infinity, Math.max(p.lo?.[i] ?? -Infinity, v - corr[i])));
        if (merit(xs) <= m0 + 1e-4 * Math.min(slope, 0)) { xn = xs; ok = true; break; }
      }
    }
    if (!ok) break;
    if (!p.hess) {
      const gl = (y: Float64Array, g1: Float64Array): Float64Array => { const t = je(y).tmulv(r.y), w = G.tmulv(r.z), u = ji(y).tmulv(r.z.subarray(0, Ji.r)), w0 = Ji.tmulv(r.z.subarray(0, Ji.r)); return g1.map((v, i) => v + t[i] + w[i] - w0[i] + u[i]); };
      const s = xn.map((v, i) => v - x[i]), y1 = gl(xn, grad(xn)), y0 = gl(x, g), yy = y1.map((v, i) => v - y0[i]), Bs = B.mulv(s), sBs = dot(s, Bs), sy = dot(s, yy);
      if (sBs > 1e-16) {
        const th = sy >= 0.2 * sBs ? 1 : (0.8 * sBs) / (sBs - sy), rr = yy.map((v, i) => th * v + (1 - th) * Bs[i]), sr = dot(s, rr), N = B.copy();
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) N.add(i, j, (rr[i] * rr[j]) / sr - (Bs[i] * Bs[j]) / sBs);
        B = N;
      }
    }
    x = xn;
  }
  const violation = Math.max(maxAbs(ce(x)), ...ci(x), 0);
  return { x, f: p.f(x), violation, kkt, iterations: it, ok: violation < Math.max(1e-5, ftol * 10) };
}

export interface CollocationProblem {
  nx: number; nu: number; N: number; T: number;
  f(x: ArrayLike<number>, u: ArrayLike<number>): ArrayLike<number>;
  x0: number[]; xT: number[];
  uLo?: number[]; uHi?: number[]; xLo?: number[]; xHi?: number[];
  /** Control effort weight; the objective is the exact integral of w·uᵀu for piecewise-linear u. */
  weight?: number;
}
export interface Trajectory { x: number[][]; u: number[][]; T: number; ok: boolean; defect: number; cost: number; iterations: number }

/** Hermite-Simpson direct collocation (compressed form: the midpoint state is eliminated, the control is linear). */
export function collocate(p: CollocationProblem, o: { guess?: (t: number) => { x: number[]; u: number[] }; maxIter?: number } = {}): Trajectory {
  const { nx, nu, N } = p, w = nx + nu, n = (N + 1) * w, h = p.T / N, wt = p.weight ?? 1;
  const X = (z: Float64Array, k: number): Float64Array => z.subarray(k * w, k * w + nx), U = (z: Float64Array, k: number): Float64Array => z.subarray(k * w + nx, (k + 1) * w);
  const defect = (xa: ArrayLike<number>, ua: ArrayLike<number>, xb: ArrayLike<number>, ub: ArrayLike<number>): Float64Array => {
    const fa = p.f(xa, ua), fb = p.f(xb, ub), xm = new Float64Array(nx), um = new Float64Array(nu), o2 = new Float64Array(nx);
    for (let i = 0; i < nx; i++) xm[i] = 0.5 * (xa[i] + xb[i]) + (h / 8) * (fa[i] - fb[i]);
    for (let i = 0; i < nu; i++) um[i] = 0.5 * (ua[i] + ub[i]);
    const fm = p.f(xm, um);
    for (let i = 0; i < nx; i++) o2[i] = xb[i] - xa[i] - (h / 6) * (fa[i] + 4 * fm[i] + fb[i]);
    return o2;
  };
  const ceq = (z: Float64Array): Float64Array => {
    const c = new Float64Array(N * nx + 2 * nx);
    for (let k = 0; k < N; k++) c.set(defect(X(z, k), U(z, k), X(z, k + 1), U(z, k + 1)), k * nx);
    for (let i = 0; i < nx; i++) { c[N * nx + i] = z[i] - p.x0[i]; c[(N + 1) * nx + i] = z[N * w + i] - p.xT[i]; }
    return c;
  };
  const jeq = (z: Float64Array): Mat => {
    const J = new Mat((N + 2) * nx, n);
    for (let k = 0; k < N; k++) {
      const loc = z.slice(k * w, (k + 2) * w), Jk = numJac((v) => defect(v.subarray(0, nx), v.subarray(nx, w), v.subarray(w, w + nx), v.subarray(w + nx)), loc, 1e-6);
      J.setBlock(k * nx, k * w, Jk);
    }
    for (let i = 0; i < nx; i++) { J.set(N * nx + i, i, 1); J.set((N + 1) * nx + i, N * w + i, 1); }
    return J;
  };
  const H = Mat.eye(n, 1e-4), lo = new Float64Array(n).fill(-Infinity), hi = new Float64Array(n).fill(Infinity), z0 = new Float64Array(n);
  for (let k = 0; k <= N; k++) {
    const g = o.guess?.((k / N) * p.T) ?? { x: p.x0.map((a, i) => a + (k / N) * (p.xT[i] - a)), u: new Array<number>(nu).fill(0) };
    z0.set(g.x, k * w); z0.set(g.u, k * w + nx);
    const c = ((2 * wt * h) / 3) * (k === 0 || k === N ? 1 : 2);
    for (let i = 0; i < nu; i++) {
      const j = k * w + nx + i;
      H.set(j, j, c + 1e-6); lo[j] = p.uLo?.[i] ?? -Infinity; hi[j] = p.uHi?.[i] ?? Infinity;
      if (k < N) { H.set(j, j + w, (wt * h) / 3); H.set(j + w, j, (wt * h) / 3); }
    }
    for (let i = 0; i < nx; i++) { if (k > 0 && k < N) { lo[k * w + i] = p.xLo?.[i] ?? -Infinity; hi[k * w + i] = p.xHi?.[i] ?? Infinity; } }
  }
  const cost = (z: Float64Array): number => { let t = 0; for (let k = 0; k < N; k++) for (let i = 0; i < nu; i++) { const a = U(z, k)[i], b = U(z, k + 1)[i]; t += ((wt * h) / 3) * (a * a + a * b + b * b); } return t; };
  const grad = (z: Float64Array): Float64Array => {
    const g = new Float64Array(n);
    for (let k = 0; k < N; k++) for (let i = 0; i < nu; i++) { const j = k * w + nx + i, a = z[j], b = z[j + w]; g[j] += ((wt * h) / 3) * (2 * a + b); g[j + w] += ((wt * h) / 3) * (a + 2 * b); }
    return g;
  };
  const r = sqp({ n, f: cost, grad, ceq, jeq, lo, hi, hess: H }, z0, { maxIter: o.maxIter ?? 80, tol: 1e-5, feasTol: 1e-7 });
  const x: number[][] = [], u: number[][] = [];
  for (let k = 0; k <= N; k++) { x.push([...X(r.x, k)]); u.push([...U(r.x, k)]); }
  return { x, u, T: p.T, ok: r.violation < 1e-5, defect: r.violation, cost: r.f, iterations: r.iterations };
}
