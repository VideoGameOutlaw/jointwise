/** Time-optimal path parameterisation by reachability analysis (TOPP-RA). */

export interface PathSample { qs: number[]; qss: number[] }
/** One linear constraint a·u + b·x + c <= 0 on path acceleration u and squared path speed x. */
export type Row = [number, number, number];
export interface ToppResult { ok: boolean; time: number; s: number[]; sdot: number[]; t: number[]; u: number[] }

/** Rows for symmetric joint velocity and acceleration limits. */
export function kinematicRows(p: PathSample, vmax: ArrayLike<number>, amax: ArrayLike<number>): Row[] {
  const o: Row[] = [];
  p.qs.forEach((d, i) => {
    o.push([d, p.qss[i], -amax[i]], [-d, -p.qss[i], -amax[i]]);
    if (d !== 0) o.push([0, d * d, -vmax[i] * vmax[i]]);
  });
  return o;
}
/** Rows for joint torque limits given m = M q', b = M q'' + C(q,q')q', g = gravity. */
export function torqueRows(m: ArrayLike<number>, b: ArrayLike<number>, g: ArrayLike<number>, tmax: ArrayLike<number>): Row[] {
  const o: Row[] = [];
  for (let i = 0; i < m.length; i++) o.push([m[i], b[i], g[i] - tmax[i]], [-m[i], -b[i], -g[i] - tmax[i]]);
  return o;
}

/** x-interval for which some u satisfies all rows and lo <= x + 2Δu <= hi. Exact Fourier-Motzkin elimination of u. */
function controllable(rows: Row[], D: number, lo: number, hi: number): [number, number] | null {
  let xl = 0, xh = 1e12;
  const up: [number, number][] = [], dn: [number, number][] = []; // u <= p + q x ; u >= p + q x
  const cut = (k: number, c: number): void => { // k x + c <= 0
    if (Math.abs(k) < 1e-14) { if (c > 1e-9) xh = -1; }
    else if (k > 0) xh = Math.min(xh, -c / k);
    else xl = Math.max(xl, -c / k);
  };
  for (const [a, b, c] of rows) {
    if (Math.abs(a) < 1e-12) cut(b, c);
    else if (a > 0) up.push([-c / a, -b / a]);
    else dn.push([-c / a, -b / a]);
  }
  up.push([hi / (2 * D), -1 / (2 * D)]); dn.push([lo / (2 * D), -1 / (2 * D)]);
  for (const [p, q] of dn) for (const [r, s] of up) cut(q - s, p - r);
  if (xl > xh + 1e-9) return null;
  return [xl, Math.max(xl, xh)];
}

/**
 * Backward pass computes the controllable set at each grid point; the forward pass then takes the largest admissible
 * acceleration. `rows[i]` are the constraints at grid point i.
 */
export function toppra(s: number[], rows: Row[][], sdStart = 0, sdEnd = 0): ToppResult {
  const N = s.length - 1, K: [number, number][] = new Array<[number, number]>(N + 1), fail: ToppResult = { ok: false, time: Infinity, s, sdot: [], t: [], u: [] };
  K[N] = [sdEnd * sdEnd, sdEnd * sdEnd];
  for (let i = N - 1; i >= 0; i--) {
    const c = controllable(rows[i], s[i + 1] - s[i], K[i + 1][0], K[i + 1][1]);
    if (!c) return fail;
    K[i] = c;
  }
  let x = sdStart * sdStart;
  if (x < K[0][0] - 1e-9 || x > K[0][1] + 1e-9) return fail;
  const xs = [x], us: number[] = [];
  for (let i = 0; i < N; i++) {
    const D = s[i + 1] - s[i];
    let hi = (K[i + 1][1] - x) / (2 * D);
    const lo = (K[i + 1][0] - x) / (2 * D);
    for (const [a, b, c] of rows[i]) if (a > 1e-12) hi = Math.min(hi, (-c - b * x) / a);
    const u = Math.max(lo, hi);
    us.push(u);
    x = Math.min(K[i + 1][1], Math.max(0, x + 2 * D * u));
    xs.push(x);
  }
  const sd = xs.map((v) => Math.sqrt(Math.max(0, v))), t = [0];
  for (let i = 0; i < N; i++) { const v = sd[i] + sd[i + 1]; t.push(t[i] + (v > 0 ? (2 * (s[i + 1] - s[i])) / v : Infinity)); }
  return { ok: Number.isFinite(t[N]), time: t[N], s, sdot: sd, t, u: us };
}

/** Path position at time t within a parameterisation. */
export function pathAt(r: ToppResult, t: number): number {
  if (t <= 0) return r.s[0];
  if (t >= r.time) return r.s[r.s.length - 1];
  let lo = 0, hi = r.t.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (r.t[m] <= t) lo = m; else hi = m; }
  const dt = t - r.t[lo];
  return r.s[lo] + r.sdot[lo] * dt + 0.5 * r.u[lo] * dt * dt;
}

/** Natural cubic spline through waypoints, parameterised by chord length; gives q, q', q''. */
export class Spline {
  readonly knots: number[];
  private readonly c: { a: number[]; b: number[]; c: number[]; d: number[] }[] = [];
  constructor(pts: number[][]) {
    const n = pts.length - 1, dim = pts[0].length;
    if (n < 1) throw new Error('a spline needs two points');
    this.knots = [0];
    for (let i = 0; i < n; i++) this.knots.push(this.knots[i] + Math.max(1e-9, Math.hypot(...pts[i + 1].map((x, k) => x - pts[i][k]))));
    const h = this.knots.slice(1).map((x, i) => x - this.knots[i]), M: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(dim).fill(0));
    for (let k = 0; k < dim; k++) {
      const cp: number[] = [0], dp: number[] = [0];
      for (let i = 1; i < n; i++) {
        const r = 6 * ((pts[i + 1][k] - pts[i][k]) / h[i] - (pts[i][k] - pts[i - 1][k]) / h[i - 1]), den = 2 * (h[i - 1] + h[i]) - h[i - 1] * cp[i - 1];
        cp.push(h[i] / den); dp.push((r - h[i - 1] * dp[i - 1]) / den);
      }
      for (let i = n - 1; i >= 1; i--) M[i][k] = dp[i] - cp[i] * M[i + 1][k];
    }
    for (let i = 0; i < n; i++) this.c.push({
      a: pts[i].slice(), b: pts[i].map((p, k) => (pts[i + 1][k] - p) / h[i] - (h[i] * (2 * M[i][k] + M[i + 1][k])) / 6),
      c: M[i].map((x) => x / 2), d: M[i].map((x, k) => (M[i + 1][k] - x) / (6 * h[i])),
    });
  }
  get length(): number { return this.knots[this.knots.length - 1]; }
  at(s: number): { q: number[]; qs: number[]; qss: number[] } {
    let i = 0;
    while (i < this.c.length - 1 && s > this.knots[i + 1]) i++;
    const x = s - this.knots[i], { a, b, c, d } = this.c[i];
    return { q: a.map((v, k) => v + x * (b[k] + x * (c[k] + x * d[k]))), qs: b.map((v, k) => v + x * (2 * c[k] + 3 * d[k] * x)), qss: c.map((v, k) => 2 * v + 6 * d[k] * x) };
  }
  /** Coefficients of each polynomial piece, lowest order first, with its duration. */
  pieces(): { coef: number[][]; T: number }[] {
    return this.c.map((p, i) => ({ T: this.knots[i + 1] - this.knots[i], coef: p.a.map((_, k) => [p.a[k], p.b[k], p.c[k], p.d[k]]) }));
  }
}
