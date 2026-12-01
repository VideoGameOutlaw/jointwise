/** Sparse symmetric LDLᵀ: minimum-degree ordering, elimination tree, up-looking factorisation. */

/** Symmetric matrix in triplet form (upper or lower; mirrored entries must be given once). */
export class SymBuilder {
  readonly n: number;
  readonly cols: Map<number, number>[];
  constructor(n: number) {
    this.n = n;
    this.cols = Array.from({ length: n }, () => new Map<number, number>());
  }
  add(i: number, j: number, v: number): void {
    const a = Math.min(i, j), b = Math.max(i, j);
    this.cols[b].set(a, (this.cols[b].get(a) ?? 0) + v);
  }
  mulv(x: ArrayLike<number>): Float64Array {
    const y = new Float64Array(this.n);
    this.cols.forEach((col, j) => col.forEach((v, i) => {
      y[i] += v * x[j];
      if (i !== j) y[j] += v * x[i];
    }));
    return y;
  }
}

/** Greedy minimum-degree ordering on the quotient-free elimination graph. Returns perm[k] = original index. */
export function minDegree(b: SymBuilder): Int32Array {
  const n = b.n, adj: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  b.cols.forEach((col, j) => { for (const i of col.keys()) if (i !== j) { adj[i].add(j); adj[j].add(i); } });
  const perm = new Int32Array(n), done = new Uint8Array(n);
  const buckets: Set<number>[] = Array.from({ length: n + 1 }, () => new Set<number>());
  for (let i = 0; i < n; i++) buckets[adj[i].size].add(i);
  let min = 0;
  for (let k = 0; k < n; k++) {
    while (min > 0 && buckets[min - 1].size) min--;
    while (!buckets[min].size) min++;
    const v = buckets[min].values().next().value as number;
    buckets[min].delete(v); done[v] = 1; perm[k] = v;
    const nb = [...adj[v]];
    for (const i of nb) {
      buckets[adj[i].size].delete(i);
      adj[i].delete(v);
    }
    for (let x = 0; x < nb.length; x++) for (let y = x + 1; y < nb.length; y++) { adj[nb[x]].add(nb[y]); adj[nb[y]].add(nb[x]); }
    for (const i of nb) { buckets[adj[i].size].add(i); if (adj[i].size < min) min = adj[i].size; }
    adj[v].clear();
  }
  return perm;
}

export class SparseLDL {
  readonly n: number;
  readonly perm: Int32Array;
  readonly nnz: number;
  private readonly lp: Int32Array;
  private readonly li: Int32Array;
  private readonly lx: Float64Array;
  private readonly D: Float64Array;
  /** Throws when a pivot vanishes. Indefinite quasi-definite matrices are fine (pivots keep their sign). */
  constructor(b: SymBuilder, perm: Int32Array = minDegree(b)) {
    const n = (this.n = b.n);
    this.perm = perm;
    const ip = new Int32Array(n);
    for (let k = 0; k < n; k++) ip[perm[k]] = k;
    const up: [number, number][][] = Array.from({ length: n }, () => []);
    b.cols.forEach((col, j) => col.forEach((v, i) => {
      const a = Math.min(ip[i], ip[j]), c = Math.max(ip[i], ip[j]);
      up[c].push([a, v]);
    }));
    const parent = new Int32Array(n).fill(-1), flag = new Int32Array(n).fill(-1), cnt = new Int32Array(n);
    for (let k = 0; k < n; k++) {
      flag[k] = k;
      for (const [i0] of up[k]) for (let i = i0; i !== k && flag[i] !== k; i = parent[i]) {
        if (parent[i] === -1) parent[i] = k;
        cnt[i]++; flag[i] = k;
      }
    }
    const lp = (this.lp = new Int32Array(n + 1));
    for (let k = 0; k < n; k++) lp[k + 1] = lp[k] + cnt[k];
    this.nnz = lp[n] + n;
    const li = (this.li = new Int32Array(lp[n])), lx = (this.lx = new Float64Array(lp[n])), D = (this.D = new Float64Array(n));
    const Y = new Float64Array(n), pat = new Int32Array(n), fill = new Int32Array(n);
    flag.fill(-1);
    for (let k = 0; k < n; k++) {
      let top = n;
      flag[k] = k;
      let scale = 0;
      for (const [i0, v] of up[k]) {
        Y[i0] += v;
        if (i0 === k) scale = Math.abs(v);
        let len = 0;
        for (let i = i0; flag[i] !== k; i = parent[i]) { pat[len++] = i; flag[i] = k; }
        while (len > 0) pat[--top] = pat[--len];
      }
      let dk = Y[k]; Y[k] = 0;
      for (; top < n; top++) {
        const i = pat[top], yi = Y[i];
        Y[i] = 0;
        const end = lp[i] + fill[i];
        let p = lp[i];
        for (; p < end; p++) Y[li[p]] -= lx[p] * yi;
        const lki = yi / D[i];
        dk -= lki * yi;
        li[p] = k; lx[p] = lki; fill[i]++;
      }
      if (!(Math.abs(dk) > 1e-14 * Math.max(scale, 1e-12))) throw new Error('zero pivot in sparse LDL');
      D[k] = dk;
    }
  }
  /** True when every pivot is positive (the matrix is positive definite). */
  get positive(): boolean { return this.D.every((d) => d > 0); }
  logDet(): number { let s = 0; for (const d of this.D) s += Math.log(Math.abs(d)); return s; }
  solve(b: ArrayLike<number>): Float64Array {
    const { n, lp, li, lx, D, perm } = this, x = new Float64Array(n), o = new Float64Array(n);
    for (let k = 0; k < n; k++) x[k] = b[perm[k]];
    for (let j = 0; j < n; j++) { const v = x[j]; for (let p = lp[j]; p < lp[j + 1]; p++) x[li[p]] -= lx[p] * v; }
    for (let j = 0; j < n; j++) x[j] /= D[j];
    for (let j = n - 1; j >= 0; j--) { let s = x[j]; for (let p = lp[j]; p < lp[j + 1]; p++) s -= lx[p] * x[li[p]]; x[j] = s; }
    for (let k = 0; k < n; k++) o[perm[k]] = x[k];
    return o;
  }
}
