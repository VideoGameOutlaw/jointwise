/** Factor graphs on manifolds: Gauss-Newton and Levenberg-Marquardt with sparse Cholesky, and incremental smoothing by Givens QR. */
import { Mat, cholesky, dot, norm } from '../math/linalg.ts';
import { SparseLDL, SymBuilder } from '../math/sparse.ts';
import { type P2, between2 } from '../math/lie.ts';
import type { Manifold } from './filters.ts';

type AnyManifold = Manifold<unknown>;
export interface Factor {
  keys: number[];
  /** Whitened residual. */
  error(v: unknown[]): ArrayLike<number>;
  /** Whitened Jacobian blocks, one per key; numeric when absent. */
  jacobians?(v: unknown[]): Mat[];
  /** Cauchy kernel width; robust weighting is off when absent. */
  robust?: number;
}
export interface OptimizeResult { iterations: number; cost: number; costs: number[]; converged: boolean; nnzL: number }

/** W with WᵀW = Σ⁻¹, for whitening. */
export function sqrtInfo(cov: Mat): Mat {
  const L = cholesky(cov);
  if (!L) throw new Error('covariance is not positive definite');
  const n = cov.r, W = new Mat(n, n);
  for (let j = 0; j < n; j++) for (let i = j; i < n; i++) { let s = i === j ? 1 : 0; for (let k = j; k < i; k++) s -= L.at(i, k) * W.at(k, j); W.set(i, j, s / L.at(i, i)); }
  return W;
}

export class Graph {
  readonly values: unknown[] = [];
  readonly manifolds: AnyManifold[] = [];
  readonly factors: Factor[] = [];
  addVariable<X>(m: Manifold<X>, x: X): number { this.manifolds.push(m as unknown as AnyManifold); this.values.push(x); return this.values.length - 1; }
  add(f: Factor): number { this.factors.push(f); return this.factors.length - 1; }
  get dim(): number { return this.manifolds.reduce((s, m) => s + m.dim, 0); }
  offsets(): number[] { const o = [0]; for (const m of this.manifolds) o.push(o[o.length - 1] + m.dim); return o; }
  private rho(f: Factor, r: ArrayLike<number>): number { const s = dot(r, r); return f.robust ? f.robust ** 2 * Math.log(1 + s / f.robust ** 2) : s; }
  cost(values = this.values): number { let c = 0; for (const f of this.factors) c += 0.5 * this.rho(f, f.error(f.keys.map((k) => values[k]))); return c; }
  linearize(f: Factor, values = this.values): { r: Float64Array; J: Mat[] } {
    const v = f.keys.map((k) => values[k]), r = Float64Array.from(f.error(v));
    const J = f.jacobians?.(v) ?? f.keys.map((k, i) => {
      const m = this.manifolds[k], A = new Mat(r.length, m.dim), d = new Float64Array(m.dim), h = 1e-6, w = v.slice();
      for (let j = 0; j < m.dim; j++) {
        d[j] = h; w[i] = m.plus(v[i], d); const a = f.error(w);
        d[j] = -h; w[i] = m.plus(v[i], d); const b = f.error(w);
        d[j] = 0;
        for (let x = 0; x < r.length; x++) A.set(x, j, (a[x] - b[x]) / (2 * h));
      }
      return A;
    });
    if (f.robust) { const w = Math.sqrt(1 / (1 + dot(r, r) / f.robust ** 2)); return { r: r.map((x) => x * w), J: J.map((A) => A.scale(w)) }; }
    return { r, J };
  }
  normal(): { H: SymBuilder; g: Float64Array } {
    const off = this.offsets(), H = new SymBuilder(this.dim), g = new Float64Array(this.dim);
    for (const f of this.factors) {
      const { r, J } = this.linearize(f);
      f.keys.forEach((ka, a) => {
        const t = J[a].tmulv(r);
        t.forEach((x, i) => { g[off[ka] + i] += x; });
        f.keys.forEach((kb, b) => {
          if (kb < ka) return;
          const B = J[a].T.mul(J[b]);
          for (let i = 0; i < B.r; i++) for (let j = ka === kb ? i : 0; j < B.c; j++) H.add(off[ka] + i, off[kb] + j, B.at(i, j));
        });
      });
    }
    return { H, g };
  }
  retract(d: ArrayLike<number>, values = this.values): unknown[] {
    const off = this.offsets();
    return values.map((x, i) => this.manifolds[i].plus(x, Array.prototype.slice.call(d, off[i], off[i + 1])));
  }
  optimize(o: { method?: 'gn' | 'lm'; maxIter?: number; tol?: number } = {}): OptimizeResult {
    let lam = (o.method ?? 'lm') === 'lm' ? 1e-4 : 0, cost = this.cost(), it = 0, converged = false, nnzL = 0, perm: Int32Array | undefined;
    const costs = [cost], lm = lam > 0;
    for (; it < (o.maxIter ?? 50) && !converged; it++) {
      const { H, g } = this.normal(), diag = Float64Array.from({ length: H.n }, (_, i) => H.cols[i].get(i) ?? 0);
      for (let tries = 0; tries < 12; tries++) {
        if (lam) for (let i = 0; i < H.n; i++) H.cols[i].set(i, diag[i] * (1 + lam) + 1e-12);
        const L = new SparseLDL(H, perm);
        perm = L.perm; nnzL = L.nnz;
        const d = L.solve(g.map((x) => -x)), next = this.retract(d), c = this.cost(next);
        if (!lm || c <= cost) {
          const drop = cost - c;
          next.forEach((x, i) => { this.values[i] = x; });
          cost = c; costs.push(c); lam = lm ? Math.max(1e-10, lam / 5) : 0;
          converged = norm(d) < (o.tol ?? 1e-9) * Math.sqrt(d.length) || (lm && Math.abs(drop) < 1e-12 * (1 + cost));
          break;
        }
        lam *= 8;
        if (tries === 11 || lam > 1e10) converged = true;
      }
    }
    return { iterations: it, cost, costs, converged, nnzL };
  }
  /** Marginal covariance of one variable. */
  marginal(key: number): Mat {
    const L = new SparseLDL(this.normal().H), off = this.offsets(), n = this.manifolds[key].dim, P = new Mat(n, n);
    for (let j = 0; j < n; j++) { const e = new Float64Array(this.dim); e[off[key] + j] = 1; const x = L.solve(e); for (let i = 0; i < n; i++) P.set(i, j, x[off[key] + i]); }
    return P;
  }
}

/** Relative SE(2) measurement with analytic Jacobians. */
export function between(a: number, b: number, z: P2, W: Mat, robust?: number): Factor {
  return {
    keys: [a, b], robust,
    error: (v) => { const e = between2(z, between2(v[0] as P2, v[1] as P2)); return W.mulv(e); },
    jacobians: (v) => {
      const d = between2(v[0] as P2, v[1] as P2), e = between2(z, d), c = Math.cos(e[2]), s = Math.sin(e[2]);
      // right perturbation of b moves e on the right; of a on the left through Ad(d⁻¹)
      const Jb = Mat.rows([[c, -s, 0], [s, c, 0], [0, 0, 1]]), cd = Math.cos(d[2]), sd = Math.sin(d[2]);
      const Ad = Mat.rows([[cd, sd, d[0] * sd - d[1] * cd], [-sd, cd, d[0] * cd + d[1] * sd], [0, 0, 1]]);
      return [W.mul(Jb).mul(Ad).scale(-1), W.mul(Jb)];
    },
  };
}
export function prior<X>(key: number, m: Manifold<X>, z: X, W: Mat): Factor { return { keys: [key], error: (v) => W.mulv(m.minus(v[0] as X, z)) }; }

/**
 * Incremental smoothing. New factors are rotated into a sparse upper-triangular R with Givens rotations; every
 * `relinearizeEvery` updates the whole problem is relinearised and refactored.
 */
export class Incremental {
  readonly graph = new Graph();
  private rows: Map<number, number>[] = [];
  private rhs: number[] = [];
  private lin: unknown[] = [];
  private pending = 0;
  private readonly every: number;
  /** Scalar operations of the last update, as a cost measure. */
  work = 0;
  constructor(relinearizeEvery = 20) { this.every = relinearizeEvery; }
  addVariable<X>(m: Manifold<X>, x: X): number {
    const k = this.graph.addVariable(m, x);
    this.lin.push(x);
    for (let i = 0; i < m.dim; i++) { this.rows.push(new Map()); this.rhs.push(0); }
    return k;
  }
  private rotateIn(row: Map<number, number>, b: number): void {
    let beta = b;
    for (;;) {
      let col = Infinity;
      for (const c of row.keys()) if (c < col) col = c;
      if (col === Infinity) return;
      const R = this.rows[col], y = row.get(col) as number, x = R.get(col) ?? 0;
      if (y === 0) { row.delete(col); continue; }
      const h = Math.hypot(x, y), c = x / h, s = y / h;
      for (const k of new Set([...R.keys(), ...row.keys()])) {
        const u = R.get(k) ?? 0, v = row.get(k) ?? 0, p = c * u + s * v, q = -s * u + c * v;
        this.work++;
        if (p !== 0) R.set(k, p);
        if (k === col || q === 0) row.delete(k); else row.set(k, q);
      }
      const r = this.rhs[col];
      this.rhs[col] = c * r + s * beta; beta = -s * r + c * beta;
    }
  }
  private insert(f: Factor): void {
    const off = this.graph.offsets(), { r, J } = this.graph.linearize(f, this.lin);
    for (let i = 0; i < r.length; i++) {
      const row = new Map<number, number>();
      f.keys.forEach((k, a) => { for (let j = 0; j < J[a].c; j++) { const v = J[a].at(i, j); if (v !== 0) row.set(off[k] + j, v); } });
      this.rotateIn(row, -r[i]);
    }
  }
  /** Adds factors and updates the estimate. */
  update(fs: Factor[]): void {
    this.work = 0;
    for (const f of fs) this.graph.add(f);
    if (++this.pending >= this.every) { this.relinearize(); return; }
    for (const f of fs) this.insert(f);
    this.solve();
  }
  relinearize(): void {
    this.pending = 0;
    this.lin = this.graph.values.slice();
    this.rows = this.rows.map(() => new Map());
    this.rhs = this.rhs.map(() => 0);
    for (const f of this.graph.factors) this.insert(f);
    this.solve();
  }
  private solve(): void {
    const n = this.rows.length, d = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let s = this.rhs[i];
      for (const [k, v] of this.rows[i]) if (k !== i) s -= v * d[k];
      const p = this.rows[i].get(i);
      if (!p) throw new Error('underconstrained variable in the incremental graph');
      d[i] = s / p;
    }
    this.graph.retract(d, this.lin).forEach((x, i) => { this.graph.values[i] = x; });
  }
}
