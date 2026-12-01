/** Dense linear algebra on row-major Float64Array matrices. */

export class Mat {
  readonly r: number;
  readonly c: number;
  readonly d: Float64Array;
  constructor(r: number, c: number, d?: ArrayLike<number>) {
    this.r = r;
    this.c = c;
    this.d = new Float64Array(r * c);
    if (d) {
      if (d.length !== r * c) throw new RangeError(`Mat ${r}x${c} needs ${r * c} entries, got ${d.length}`);
      this.d.set(d);
    }
  }
  static eye(n: number, s = 1): Mat {
    const m = new Mat(n, n);
    for (let i = 0; i < n; i++) m.d[i * n + i] = s;
    return m;
  }
  static diag(v: ArrayLike<number>): Mat {
    const m = new Mat(v.length, v.length);
    for (let i = 0; i < v.length; i++) m.d[i * v.length + i] = v[i];
    return m;
  }
  static rows(rows: readonly ArrayLike<number>[]): Mat {
    const c = rows.length ? rows[0].length : 0;
    const m = new Mat(rows.length, c);
    rows.forEach((row, i) => {
      if (row.length !== c) throw new RangeError('ragged rows');
      for (let j = 0; j < c; j++) m.d[i * c + j] = row[j];
    });
    return m;
  }
  static col(v: ArrayLike<number>): Mat { return new Mat(v.length, 1, v); }
  at(i: number, j: number): number { return this.d[i * this.c + j]; }
  set(i: number, j: number, v: number): void { this.d[i * this.c + j] = v; }
  add(i: number, j: number, v: number): void { this.d[i * this.c + j] += v; }
  copy(): Mat { return new Mat(this.r, this.c, this.d); }
  row(i: number): Float64Array { return this.d.slice(i * this.c, (i + 1) * this.c); }
  column(j: number): Float64Array {
    const o = new Float64Array(this.r);
    for (let i = 0; i < this.r; i++) o[i] = this.d[i * this.c + j];
    return o;
  }
  get T(): Mat {
    const m = new Mat(this.c, this.r);
    for (let i = 0; i < this.r; i++) for (let j = 0; j < this.c; j++) m.d[j * this.r + i] = this.d[i * this.c + j];
    return m;
  }
  mul(b: Mat): Mat {
    if (this.c !== b.r) throw new RangeError(`shape ${this.r}x${this.c} * ${b.r}x${b.c}`);
    const m = new Mat(this.r, b.c);
    for (let i = 0; i < this.r; i++) for (let k = 0; k < this.c; k++) {
      const a = this.d[i * this.c + k];
      if (a === 0) continue;
      for (let j = 0, o = i * b.c, p = k * b.c; j < b.c; j++) m.d[o + j] += a * b.d[p + j];
    }
    return m;
  }
  mulv(v: ArrayLike<number>): Float64Array {
    if (this.c !== v.length) throw new RangeError(`shape ${this.r}x${this.c} * ${v.length}`);
    const o = new Float64Array(this.r);
    for (let i = 0, k = 0; i < this.r; i++) {
      let s = 0;
      for (let j = 0; j < this.c; j++, k++) s += this.d[k] * v[j];
      o[i] = s;
    }
    return o;
  }
  /** transpose(this) * v */
  tmulv(v: ArrayLike<number>): Float64Array {
    if (this.r !== v.length) throw new RangeError('shape in tmulv');
    const o = new Float64Array(this.c);
    for (let i = 0; i < this.r; i++) {
      const a = v[i];
      if (a === 0) continue;
      for (let j = 0, k = i * this.c; j < this.c; j++) o[j] += this.d[k + j] * a;
    }
    return o;
  }
  plus(b: Mat, s = 1): Mat {
    if (this.r !== b.r || this.c !== b.c) throw new RangeError('shape in plus');
    const m = this.copy();
    for (let i = 0; i < m.d.length; i++) m.d[i] += s * b.d[i];
    return m;
  }
  minus(b: Mat): Mat { return this.plus(b, -1); }
  scale(s: number): Mat {
    const m = this.copy();
    for (let i = 0; i < m.d.length; i++) m.d[i] *= s;
    return m;
  }
  sym(): Mat { return this.plus(this.T).scale(0.5); }
  maxAbs(): number {
    let m = 0;
    for (const x of this.d) m = Math.max(m, Math.abs(x));
    return m;
  }
  block(i0: number, j0: number, r: number, c: number): Mat {
    const m = new Mat(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) m.d[i * c + j] = this.at(i0 + i, j0 + j);
    return m;
  }
  setBlock(i0: number, j0: number, b: Mat): void {
    for (let i = 0; i < b.r; i++) for (let j = 0; j < b.c; j++) this.set(i0 + i, j0 + j, b.at(i, j));
  }
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export const norm = (a: ArrayLike<number>): number => Math.sqrt(dot(a, a));
export function maxAbs(a: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m;
}

/** LU with partial pivoting; throws on exact singularity. */
export class LU {
  readonly n: number;
  readonly lu: Float64Array;
  readonly piv: Int32Array;
  readonly sign: number;
  constructor(a: Mat) {
    if (a.r !== a.c) throw new RangeError('LU needs a square matrix');
    const n = (this.n = a.r);
    const m = (this.lu = a.d.slice());
    this.piv = new Int32Array(n);
    let sign = 1;
    for (let i = 0; i < n; i++) this.piv[i] = i;
    for (let k = 0; k < n; k++) {
      let p = k;
      for (let i = k + 1; i < n; i++) if (Math.abs(m[i * n + k]) > Math.abs(m[p * n + k])) p = i;
      if (!(Math.abs(m[p * n + k]) > 0)) throw new Error('singular matrix');
      if (p !== k) {
        sign = -sign;
        for (let j = 0; j < n; j++) { const t = m[k * n + j]; m[k * n + j] = m[p * n + j]; m[p * n + j] = t; }
        const t = this.piv[k]; this.piv[k] = this.piv[p]; this.piv[p] = t;
      }
      const inv = 1 / m[k * n + k];
      for (let i = k + 1; i < n; i++) {
        const f = (m[i * n + k] *= inv);
        if (f === 0) continue;
        for (let j = k + 1; j < n; j++) m[i * n + j] -= f * m[k * n + j];
      }
    }
    this.sign = sign;
  }
  solve(b: ArrayLike<number>): Float64Array {
    const { n, lu } = this, x = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = b[this.piv[i]];
      for (let j = 0; j < i; j++) s -= lu[i * n + j] * x[j];
      x[i] = s;
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i];
      for (let j = i + 1; j < n; j++) s -= lu[i * n + j] * x[j];
      x[i] = s / lu[i * n + i];
    }
    return x;
  }
  solveMat(b: Mat): Mat {
    const o = new Mat(b.r, b.c);
    for (let j = 0; j < b.c; j++) {
      const x = this.solve(b.column(j));
      for (let i = 0; i < b.r; i++) o.set(i, j, x[i]);
    }
    return o;
  }
  det(): number {
    let d = this.sign;
    for (let i = 0; i < this.n; i++) d *= this.lu[i * this.n + i];
    return d;
  }
}
export const solve = (a: Mat, b: ArrayLike<number>): Float64Array => new LU(a).solve(b);
export const inverse = (a: Mat): Mat => new LU(a).solveMat(Mat.eye(a.r));

/** Lower Cholesky factor, or null when the matrix is not positive definite. */
export function cholesky(a: Mat): Mat | null {
  const n = a.r, l = new Mat(n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = a.d[i * n + j];
    for (let k = 0; k < j; k++) s -= l.d[i * n + k] * l.d[j * n + k];
    if (i === j) {
      if (!(s > 0)) return null;
      l.d[i * n + i] = Math.sqrt(s);
    } else l.d[i * n + j] = s / l.d[j * n + j];
  }
  return l;
}
export function cholSolve(l: Mat, b: ArrayLike<number>): Float64Array {
  const n = l.r, x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= l.d[i * n + k] * x[k];
    x[i] = s / l.d[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let k = i + 1; k < n; k++) s -= l.d[k * n + i] * x[k];
    x[i] = s / l.d[i * n + i];
  }
  return x;
}
export function spdInverse(a: Mat): Mat {
  const l = cholesky(a);
  if (!l) throw new Error('matrix is not positive definite');
  const o = new Mat(a.r, a.r), e = new Float64Array(a.r);
  for (let j = 0; j < a.r; j++) {
    e.fill(0); e[j] = 1;
    const x = cholSolve(l, e);
    for (let i = 0; i < a.r; i++) o.set(i, j, x[i]);
  }
  return o;
}

/** Symmetric eigen-decomposition by cyclic Jacobi. Ascending values; columns of V are vectors. */
export function eigSym(a0: Mat): { w: Float64Array; V: Mat } {
  const n = a0.r, a = a0.copy(), V = Mat.eye(n);
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a.at(i, j) ** 2;
    if (off < 1e-300 || Math.sqrt(off) < 1e-15 * (a.maxAbs() + 1e-300)) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = a.at(p, q);
      if (apq === 0) continue;
      const th = (a.at(q, q) - a.at(p, p)) / (2 * apq);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const x = a.at(k, p), y = a.at(k, q); a.set(k, p, c * x - s * y); a.set(k, q, s * x + c * y); }
      for (let k = 0; k < n; k++) { const x = a.at(p, k), y = a.at(q, k); a.set(p, k, c * x - s * y); a.set(q, k, s * x + c * y); }
      for (let k = 0; k < n; k++) { const x = V.at(k, p), y = V.at(k, q); V.set(k, p, c * x - s * y); V.set(k, q, s * x + c * y); }
    }
  }
  const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => a.at(i, i) - a.at(j, j));
  const W = new Float64Array(n), U = new Mat(n, n);
  idx.forEach((k, j) => { W[j] = a.at(k, k); for (let i = 0; i < n; i++) U.set(i, j, V.at(i, k)); });
  return { w: W, V: U };
}

/** Singular values (descending) with right vectors, from the eigenproblem of AᵀA refined by one-sided Jacobi. */
export function svd(a0: Mat): { U: Mat; s: Float64Array; V: Mat } {
  if (a0.r < a0.c) { const t = svd(a0.T); return { U: t.V, s: t.s, V: t.U }; }
  const a = a0.copy(), n = a.c, V = Mat.eye(n);
  for (let sweep = 0; sweep < 60; sweep++) {
    let rotated = false;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < a.r; k++) { const u = a.at(k, p), v = a.at(k, q); x += u * u; y += v * v; z += u * v; }
      if (Math.abs(z) <= 1e-15 * Math.sqrt(x * y) || z === 0) continue;
      rotated = true;
      const th = (y - x) / (2 * z), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(1 + th * th));
      const c = 1 / Math.sqrt(1 + t * t), s = c * t;
      for (let k = 0; k < a.r; k++) { const u = a.at(k, p), v = a.at(k, q); a.set(k, p, c * u - s * v); a.set(k, q, s * u + c * v); }
      for (let k = 0; k < n; k++) { const u = V.at(k, p), v = V.at(k, q); V.set(k, p, c * u - s * v); V.set(k, q, s * u + c * v); }
    }
    if (!rotated) break;
  }
  const sv = Array.from({ length: n }, (_, j) => norm(a.column(j)));
  const idx = sv.map((_, i) => i).sort((i, j) => sv[j] - sv[i]);
  const U = new Mat(a.r, n), W = new Mat(n, n), s = new Float64Array(n);
  idx.forEach((k, j) => {
    s[j] = sv[k];
    for (let i = 0; i < a.r; i++) U.set(i, j, sv[k] > 0 ? a.at(i, k) / sv[k] : 0);
    for (let i = 0; i < n; i++) W.set(i, j, V.at(i, k));
  });
  return { U, s, V: W };
}

/** Moore-Penrose pseudo-inverse with relative cutoff. */
export function pinv(a: Mat, tol = 1e-10): Mat {
  const { U, s, V } = svd(a), k = s.length, m = new Mat(a.c, a.r);
  for (let q = 0; q < k; q++) {
    if (s[q] <= tol * (s[0] || 1)) continue;
    for (let i = 0; i < a.c; i++) for (let j = 0; j < a.r; j++) m.add(i, j, (V.at(i, q) * U.at(j, q)) / s[q]);
  }
  return m;
}

/** Eigenvalues of a general real matrix (Hessenberg reduction, then Francis double-shift QR). */
export function eigenvalues(a0: Mat): { re: number; im: number }[] {
  const n = a0.r, a = a0.copy(), H = (i: number, j: number): number => a.d[i * n + j];
  for (let m = 1; m < n - 1; m++) {
    let x = 0, p = m;
    for (let j = m; j < n; j++) if (Math.abs(H(j, m - 1)) > Math.abs(x)) { x = H(j, m - 1); p = j; }
    if (p !== m) {
      for (let j = m - 1; j < n; j++) { const t = H(p, j); a.set(p, j, H(m, j)); a.set(m, j, t); }
      for (let j = 0; j < n; j++) { const t = H(j, p); a.set(j, p, H(j, m)); a.set(j, m, t); }
    }
    if (x === 0) continue;
    for (let i = m + 1; i < n; i++) {
      const y = H(i, m - 1) / x;
      if (y === 0) continue;
      a.set(i, m - 1, 0);
      for (let j = m; j < n; j++) a.add(i, j, -y * H(m, j));
      for (let j = 0; j < n; j++) a.add(j, m, y * H(j, i));
    }
  }
  const out: { re: number; im: number }[] = [];
  let hi = n - 1, iter = 0;
  const anorm = a.maxAbs() || 1;
  while (hi >= 0) {
    let l = hi;
    for (; l > 0; l--) {
      const s = Math.abs(H(l - 1, l - 1)) + Math.abs(H(l, l)) || anorm;
      if (Math.abs(H(l, l - 1)) < 1e-15 * s) { a.set(l, l - 1, 0); break; }
    }
    if (l === hi) { out.push({ re: H(hi, hi), im: 0 }); hi--; iter = 0; continue; }
    if (l === hi - 1) {
      const p = (H(l, l) + H(hi, hi)) / 2, det = H(l, l) * H(hi, hi) - H(l, hi) * H(hi, l), disc = p * p - det;
      if (disc >= 0) { const r = p + Math.sign(p || 1) * Math.sqrt(disc); out.push({ re: r, im: 0 }, { re: r === 0 ? 0 : det / r, im: 0 }); }
      else out.push({ re: p, im: Math.sqrt(-disc) }, { re: p, im: -Math.sqrt(-disc) });
      hi -= 2; iter = 0; continue;
    }
    if (++iter > 300) throw new Error('QR iteration did not converge');
    let s = H(hi - 1, hi - 1) + H(hi, hi), t = H(hi - 1, hi - 1) * H(hi, hi) - H(hi - 1, hi) * H(hi, hi - 1);
    if (iter % 11 === 10) { const w = Math.abs(H(hi, hi - 1)) + Math.abs(H(hi - 1, hi - 2)); s = 1.5 * w; t = w * w; }
    let x = H(l, l) * H(l, l) + H(l, l + 1) * H(l + 1, l) - s * H(l, l) + t;
    let y = H(l + 1, l) * (H(l, l) + H(l + 1, l + 1) - s);
    let z = H(l + 2, l + 1) * H(l + 1, l);
    for (let k = l; k < hi; k++) {
      const three = k < hi - 1, nrm = Math.hypot(x, y, three ? z : 0);
      if (nrm !== 0) {
        const al = x > 0 ? -nrm : nrm;
        const v0 = x - al, v1 = y, v2 = three ? z : 0, b = 2 / (v0 * v0 + v1 * v1 + v2 * v2);
        for (let j = 0; j < n; j++) {
          const q = b * (v0 * H(k, j) + v1 * H(k + 1, j) + (three ? v2 * H(k + 2, j) : 0));
          a.add(k, j, -q * v0); a.add(k + 1, j, -q * v1); if (three) a.add(k + 2, j, -q * v2);
        }
        for (let i = 0; i < n; i++) {
          const q = b * (v0 * H(i, k) + v1 * H(i, k + 1) + (three ? v2 * H(i, k + 2) : 0));
          a.add(i, k, -q * v0); a.add(i, k + 1, -q * v1); if (three) a.add(i, k + 2, -q * v2);
        }
      }
      x = H(k + 1, k);
      y = k + 2 < n ? H(k + 2, k) : 0;
      z = k + 3 < n ? H(k + 3, k) : 0;
      if (k === hi - 2) z = 0;
    }
    for (let i = 2; i < n; i++) for (let j = 0; j < i - 1; j++) a.set(i, j, 0);
  }
  return out;
}

/** Matrix exponential by scaling and squaring of a Taylor series. */
export function expm(a: Mat): Mat {
  const s = Math.max(0, Math.ceil(Math.log2(a.maxAbs() * a.r + 1e-300)) + 2);
  const b = a.scale(2 ** -s);
  let term = Mat.eye(a.r), sum = Mat.eye(a.r);
  for (let k = 1; k <= 16; k++) { term = term.mul(b).scale(1 / k); sum = sum.plus(term); }
  for (let i = 0; i < s; i++) sum = sum.mul(sum);
  return sum;
}

/** Central-difference Jacobian of f at x. */
export function numJac(f: (x: Float64Array) => ArrayLike<number>, x: ArrayLike<number>, h = 1e-6): Mat {
  const n = x.length, y = Float64Array.from(x as ArrayLike<number>);
  let J: Mat | null = null;
  for (let j = 0; j < n; j++) {
    const x0 = y[j], s = h * Math.max(1, Math.abs(x0));
    y[j] = x0 + s; const a = Float64Array.from(f(y));
    y[j] = x0 - s; const b = Float64Array.from(f(y));
    y[j] = x0;
    J ??= new Mat(a.length, n);
    for (let i = 0; i < a.length; i++) J.set(i, j, (a[i] - b[i]) / (2 * s));
  }
  return J ?? new Mat(0, 0);
}
