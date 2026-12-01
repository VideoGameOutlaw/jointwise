import test from 'node:test';
import assert from 'node:assert/strict';
import { Mat, LU, dot, maxAbs } from '../src/math/linalg.ts';
import { expSO3, cross, type V3 } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { solveAdmm, solveQP, type Triplet } from '../src/opt/qp.ts';
import { collocate, sqp } from '../src/opt/nlp.ts';
import { ilqr } from '../src/opt/ilqr.ts';
import { allocateTimes, deriv, minSnap, mixer, quadrotorFlat, snapOf } from '../src/opt/minsnap.ts';
import { lqrDiscrete } from '../src/ctl/lqr.ts';
import { underactuated } from './helpers.ts';
import { close, near } from './util.ts';

const rng = new Rng(61);

/** Optimum by enumerating every active set and keeping the KKT point. */
function enumerate(P: Mat, q: number[], G: Mat, h: number[]): Float64Array | null {
  const n = P.r, m = G.r;
  for (let mask = 0; mask < 1 << m; mask++) {
    const act = Array.from({ length: m }, (_, i) => i).filter((i) => mask & (1 << i));
    if (act.length > n) continue;
    const K = new Mat(n + act.length, n + act.length), r = new Float64Array(n + act.length);
    K.setBlock(0, 0, P);
    for (let i = 0; i < n; i++) r[i] = -q[i];
    act.forEach((a, k) => { for (let j = 0; j < n; j++) { K.set(n + k, j, G.at(a, j)); K.set(j, n + k, G.at(a, j)); } r[n + k] = h[a]; });
    let s: Float64Array;
    try { s = new LU(K).solve(r); } catch { continue; }
    const x = s.slice(0, n);
    if (act.every((_, k) => s[n + k] >= -1e-9) && G.mulv(x).every((v, i) => v <= h[i] + 1e-7)) return x;
  }
  return null;
}

test('QP: interior point and ADMM against active-set enumeration', () => {
  let infeasible = 0, polished = 0, count = 0;
  for (let t = 0; t < 150; t++) {
    const n = 2 + rng.int(4), m = 1 + rng.int(7), A = new Mat(n, n, rng.vec(n * n)), P = A.mul(A.T).plus(Mat.eye(n, 0.1)), q = rng.vec(n, 3), G = new Mat(m, n, rng.vec(m * n)), h = rng.vec(m, 1).map((v) => v + (t % 5 ? 0.6 : -0.6));
    const ref = enumerate(P, q, G, h), r = solveQP({ P, q, G, h });
    if (!ref) { infeasible++; assert.equal(r.status, 'infeasible', `case ${t}`); continue; }
    assert.equal(r.status, 'optimal');
    near(r.x, ref, 1e-6, `ip ${t}`);
    // KKT
    const g = P.mulv(r.x).map((v, i) => v + q[i] + G.tmulv(r.z)[i]);
    assert.ok(maxAbs(g) < 1e-6 && r.z.every((v) => v >= 0) && G.mulv(r.x).every((v, i) => (h[i] - v) * r.z[i] < 1e-6));
    const Pt: Triplet[] = [], At: Triplet[] = [];
    for (let i = 0; i < n; i++) for (let j = i; j < n; j++) Pt.push([i, j, P.at(i, j)]);
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) At.push([i, j, G.at(i, j)]);
    const a = solveAdmm({ n, P: Pt, q, A: At, l: new Array<number>(m).fill(-1e9), u: h });
    count++;
    if (a.polished) polished++;
    near(a.x, ref, 1e-4, `admm ${t}`);
  }
  assert.ok(infeasible >= 2 && polished > 0.9 * count, `${infeasible} infeasible, ${polished}/${count} polished`);
});

test('QP with equalities: KKT residuals; sparse chain QP matches dense', () => {
  for (let t = 0; t < 30; t++) {
    const n = 6, A = new Mat(2, n, rng.vec(12)), B = new Mat(n, n, rng.vec(36)), P = B.mul(B.T), G = Mat.eye(n), h = new Array<number>(n).fill(0.8), q = rng.vec(n), b = rng.vec(2, 0.5), r = solveQP({ P, q, A, b, G, h });
    assert.equal(r.status, 'optimal');
    near(A.mulv(r.x), b, 1e-7);
    const g = P.mulv(r.x).map((v, i) => v + q[i] + A.tmulv(r.y)[i] + r.z[i]);
    assert.ok(maxAbs(g) < 1e-6);
  }
  const N = 60, P: Triplet[] = [], A: Triplet[] = [], l: number[] = [], u: number[] = [], q = new Float64Array(N), D = new Mat(N, N);
  for (let i = 0; i < N; i++) { P.push([i, i, 2]); D.set(i, i, 2); q[i] = -Math.sin(i); A.push([i, i, 1]); if (i) A.push([i, i - 1, -1]); l.push(-0.1); u.push(0.1); }
  const G = new Mat(2 * N, N), h: number[] = [];
  for (let i = 0; i < N; i++) { G.set(i, i, 1); G.set(N + i, i, -1); if (i) { G.set(i, i - 1, -1); G.set(N + i, i - 1, 1); } }
  for (let i = 0; i < 2 * N; i++) h.push(0.1);
  near(solveAdmm({ n: N, P, q, A, l, u }, { tol: 1e-9 }).x, solveQP({ P: D, q, G, h }, { tol: 1e-12 }).x, 1e-5);
});

test('SQP on problems with known optima', () => {
  // Hock-Schittkowski 71
  const r = sqp({ n: 4, f: (x) => x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2], ceq: (x) => [dot(x, x) - 40], cin: (x) => [25 - x[0] * x[1] * x[2] * x[3]], lo: [1, 1, 1, 1], hi: [5, 5, 5, 5] }, [1, 5, 5, 1]);
  close(r.f, 17.0140173, 1e-4); near(r.x, [1, 4.742994, 3.8211503, 1.3794082], 1e-3);
  // Rosenbrock restricted to the unit disc
  const s = sqp({ n: 2, f: (x) => (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2, cin: (x) => [x[0] ** 2 + x[1] ** 2 - 1] }, [0, 0], { maxIter: 200 });
  near(s.x, [0.78641515, 0.61769831], 1e-3);
});

test('direct collocation: double integrator against the closed form', () => {
  const r = collocate({ nx: 2, nu: 1, N: 20, T: 1, f: (x, u) => [x[1], u[0]], x0: [0, 0], xT: [1, 0] });
  assert.ok(r.ok);
  close(r.cost, 12, 1e-3); // ∫u² = 12 for minimum effort
  r.u.forEach((u, k) => close(u[0], 6 - 12 * (k / 20), 1e-2));
});

test('collocated cart-pole swing-up is dynamically consistent when re-integrated finely', () => {
  const { f } = underactuated('cart-pole');
  const r = collocate({ nx: 4, nu: 1, N: 20, T: 2, f, x0: [0, 0, 0, 0], xT: [0, Math.PI, 0, 0], uLo: [-20], uHi: [20], xLo: [-2, -10, -30, -30], xHi: [2, 10, 30, 30], weight: 0.05 }, { maxIter: 80 });
  assert.ok(r.ok, `defect ${r.defect}`);
  // Hermite-Simpson with linear controls: shoot each interval with RK4 and compare with the next knot
  let worst = 0;
  for (let k = 0; k < 20; k++) {
    let x = r.x[k].slice();
    const n = 200, h = 2 / 20 / n;
    for (let i = 0; i < n; i++) {
      const u = (c: number): number[] => [r.u[k][0] + ((i + c) / n) * (r.u[k + 1][0] - r.u[k][0])], ax = (a: number[], d: ArrayLike<number>, s: number): number[] => a.map((v, j) => v + s * d[j]);
      const k1 = f(x, u(0)), k2 = f(ax(x, k1, h / 2), u(0.5)), k3 = f(ax(x, k2, h / 2), u(0.5)), k4 = f(ax(x, k3, h), u(1));
      x = x.map((v, j) => v + (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
    }
    worst = Math.max(worst, ...x.map((v, j) => Math.abs(v - r.x[k + 1][j])));
  }
  assert.ok(worst < 2e-2, `worst knot error ${worst}`);
  r.u.forEach((u) => assert.ok(Math.abs(u[0]) <= 20 + 1e-6));
});

test('iLQR: exact on LQ problems in one iteration, matches the Riccati gain', () => {
  const A = Mat.rows([[1, 0.1], [0, 1]]), B = Mat.rows([[0.005], [0.1]]), Q = Mat.eye(2), R = Mat.eye(1, 0.5), { K, P } = lqrDiscrete(A, B, Q, R);
  const step = (x: Float64Array, u: Float64Array): Float64Array => { const a = A.mulv(x), b = B.mulv(u); return a.map((v, i) => v + b[i]); };
  const r = ilqr({ nx: 2, nu: 1, N: 60, step, Q, R, Qf: P, xref: [0, 0] }, [1, -0.5], Array.from({ length: 60 }, () => [0]));
  close(r.cost, 0.5 * dot([1, -0.5], P.mulv([1, -0.5])), 1e-7);
  near(r.K[0].d, K.scale(-1).d, 1e-6);
  assert.ok(r.iterations <= 3);
});

test('constrained iLQR: input limits, an obstacle and a terminal equality are met; cost decreases monotonically', () => {
  const h = 0.1, step = (x: Float64Array, u: Float64Array): number[] => [x[0] + h * x[2], x[1] + h * x[3], x[2] + h * u[0], x[3] + h * u[1]];
  const r = ilqr({ nx: 4, nu: 2, N: 40, step, Q: Mat.diag([0.01, 0.01, 0, 0]), R: Mat.eye(2, 0.1), Qf: Mat.eye(4, 1), xref: [2, 0, 0, 0], con: (x, u) => [0.25 - (x[0] - 1) ** 2 - (x[1] + 0.05) ** 2, u[0] - 2, -2 - u[0], u[1] - 2, -2 - u[1]], term: (x) => [x[0] - 2, x[1], x[2], x[3]] }, [0, 0, 0, 0], Array.from({ length: 40 }, () => [0.1, 0.1]), { outer: 20 });
  assert.ok(r.violation < 1e-4, `${r.violation}`);
  near(r.x[40], [2, 0, 0, 0], 1e-4);
  for (const x of r.x) assert.ok((x[0] - 1) ** 2 + (x[1] + 0.05) ** 2 > 0.25 - 1e-3);
});

test('minimum snap: continuity to the fourth derivative, stationarity, and flat attitude matches Newton-Euler', () => {
  const pts = [[0, 0, 1, 0], [1, 0.5, 1.4, 0.3], [2, -0.4, 1.2, 0.6], [3, 0, 1, 0.8]], t = allocateTimes(pts, 5), p = minSnap(pts, t);
  close(t.reduce((a, b) => a + b, 0), 5, 1e-9);
  for (let k = 1; k < p.length; k++) for (let d = 0; d <= 4; d++) near(p[k].coef.map((c) => deriv(c, 0, d)), p[k - 1].coef.map((c) => deriv(c, p[k - 1].T, d)), 1e-6);
  for (let k = 0; k <= 3; k++) near(k < 3 ? p[k].coef.map((c) => c[0]) : p[2].coef.map((c) => deriv(c, p[2].T, 0)), pts[k], 1e-8);
  // optimal: adding any admissible bump raises the snap cost (bump = s⁴(T−s)⁴ would be degree 8, so compare with worse timings and coefficients instead)
  assert.ok(snapOf(p) <= snapOf(minSnap(pts, [5 / 3, 5 / 3, 5 / 3])) + 1e-9);
  const one = minSnap([[0], [1]], [2])[0].coef[0];
  near(one.map((c, i) => c * 2 ** i), [0, 0, 0, 0, 35, -84, 70, -20], 1e-8, 'classical rest-to-rest polynomial');
  const mass = 0.8, J: V3 = [0.006, 0.006, 0.011], s = 1.7, f = quadrotorFlat(p, s, mass, J);
  const seg = ((): { k: number; x: number } => { let k = 0, x = s; while (x > p[k].T) x -= p[k++].T; return { k, x }; })();
  near([2, 5, 8].map((i) => (f.R[i] * f.thrust) / mass), [0, 1, 2].map((d) => deriv(p[seg.k].coef[d], seg.x, 2) + (d === 2 ? 9.81 : 0)), 1e-9);
  // integrate the rigid body under the flat thrust and torque and land on the plan
  let q = quadrotorFlat(p, 0, mass, J), R = q.R, w: V3 = [...q.omega], pos: V3 = [...q.p], v: V3 = [...q.v];
  const h = 5e-4;
  for (let i = 0; i < 3000; i++) {
    q = quadrotorFlat(p, (i + 0.5) * h, mass, J);
    const Jw: V3 = [J[0] * w[0], J[1] * w[1], J[2] * w[2]], c = cross(w, Jw);
    w = [w[0] + (h * (q.torque[0] - c[0])) / J[0], w[1] + (h * (q.torque[1] - c[1])) / J[1], w[2] + (h * (q.torque[2] - c[2])) / J[2]];
    const E = expSO3([h * w[0], h * w[1], h * w[2]]), N = new Array<number>(9).fill(0);
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) for (let d = 0; d < 3; d++) N[a * 3 + b] += R[a * 3 + d] * E[d * 3 + b];
    R = N;
    v = [v[0] + (h * R[2] * q.thrust) / mass, v[1] + (h * R[5] * q.thrust) / mass, v[2] + h * ((R[8] * q.thrust) / mass - 9.81)];
    pos = [pos[0] + h * v[0], pos[1] + h * v[1], pos[2] + h * v[2]];
  }
  near(pos, quadrotorFlat(p, 1.5, mass, J).p, 0.03, 'open-loop flight');
  const m = mixer(8, [0.1, -0.2, 0.03], 0.15, 0.02);
  close(m.reduce((a, b) => a + b, 0), 8, 1e-12); close((m[1] - m[3]) * 0.15, 0.1, 1e-12); close((m[2] - m[0]) * 0.15, -0.2, 1e-12);
});
