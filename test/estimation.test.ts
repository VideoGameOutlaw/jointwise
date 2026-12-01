import test from 'node:test';
import assert from 'node:assert/strict';
import { Mat, dot, numJac, spdInverse } from '../src/math/linalg.ts';
import { type P2, type Pose, type V3, between2, expSE3, expSO3, logSO3, mul2, pinvert, pmul, rmul, rot, rotT, rT, sub3 } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { compile, framePose } from '../src/model/model.ts';
import { arm6rSpec } from '../src/kin/ik6r.ts';
import { ekfPredict, ekfUpdate, imuPredict, manifoldMean, navManifold, navStep, nees, ParticleFilter, se2, se3, so3, ukfPredict, ukfUpdate, vecSpace, type Belief, type Manifold, type NavState } from '../src/est/filters.ts';
import { Preintegrated } from '../src/est/preintegration.ts';
import { between, Graph, Incremental, prior, sqrtInfo } from '../src/est/graph.ts';
import { driveLoop, floorPlan, match, odometry, raycast, scan, Slam2D } from '../src/est/slam2d.ts';
import { calibrateOffsets, handEye, motions, rotationGap } from '../src/est/calibration.ts';
import { close, near } from './util.ts';

const rng = new Rng(81);

test('linear-Gaussian case: EKF and UKF both equal the textbook Kalman filter', () => {
  const M = vecSpace(2), A = Mat.rows([[1, 0.1], [0, 1]]), Q = Mat.diag([1e-3, 1e-2]), R = Mat.eye(1, 0.04), H = Mat.rows([[1, 0]]);
  let a: Belief<Float64Array> = { x: Float64Array.from([0, 1]), P: Mat.eye(2) }, b = a, x: Float64Array = a.x, P = a.P;
  for (let k = 0; k < 40; k++) {
    const z = [0.1 * k + 0.2 * rng.normal()];
    a = ekfUpdate(M, ekfPredict(M, a, (s) => A.mulv(s), Q), (s) => [s[0]], z, R);
    b = ukfUpdate(M, ukfPredict(M, b, (s) => A.mulv(s), Q), (s) => [s[0]], z, R);
    x = A.mulv(x); P = A.mul(P).mul(A.T).plus(Q);
    const S = H.mul(P).mul(H.T).plus(R).d[0], K = P.mul(H.T).scale(1 / S);
    const r = z[0] - x[0];
    x = x.map((v, i) => v + K.d[i] * r); P = P.minus(K.mul(H).mul(P));
  }
  near(a.x, x, 1e-8); near(b.x, x, 1e-7); near(a.P.d, P.d, 1e-8); near(b.P.d, P.d, 1e-7);
});

/** Average NEES over many runs must sit in the chi-square band for a consistent filter. */
function consistency<X>(M: Manifold<X>, o: { truth0: X; f: (x: X) => X; h: (x: X) => number[]; Q: Mat; R: Mat; P0: Mat; filter: 'ekf' | 'ukf'; runs: number; steps: number }): { nees: number; nis: number } {
  const sq = (P: Mat): number[] => Array.from({ length: P.r }, (_, i) => Math.sqrt(P.at(i, i)));
  let sn = 0, si = 0, n = 0;
  for (let r = 0; r < o.runs; r++) {
    let t = o.truth0, b: Belief<X> = { x: M.plus(o.truth0, sq(o.P0).map((s) => s * rng.normal())), P: o.P0 };
    for (let k = 0; k < o.steps; k++) {
      t = M.plus(o.f(t), sq(o.Q).map((s) => s * rng.normal()));
      const z = o.h(t).map((v, i) => v + Math.sqrt(o.R.at(i, i)) * rng.normal());
      const u = o.filter === 'ekf' ? ekfUpdate(M, ekfPredict(M, b, o.f, o.Q), o.h, z, o.R) : ukfUpdate(M, ukfPredict(M, b, o.f, o.Q), o.h, z, o.R);
      b = u; sn += nees(M, b, t); si += u.nis; n++;
    }
  }
  return { nees: sn / n, nis: si / n };
}
test('filters on SE(2), SO(3) and SE(3) are consistent: NEES and NIS match their degrees of freedom', () => {
  const marks = [[0, 0], [6, 0], [3, 5]];
  for (const filter of ['ekf', 'ukf'] as const) {
    const c = consistency(se2, { truth0: [1, 1, 0.3], f: (x: P2) => mul2(x, [0.2, 0, 0.08]), h: (x) => marks.map(([a, b]) => Math.hypot(a - x[0], b - x[1])), Q: Mat.diag([4e-4, 1e-4, 1e-4]), R: Mat.eye(3, 0.01), P0: Mat.diag([0.01, 0.01, 0.01]), filter, runs: 40, steps: 40 });
    assert.ok(Math.abs(c.nees - 3) < 0.35 && Math.abs(c.nis - 3) < 0.25, `${filter} se2 ${JSON.stringify(c)}`);
    const s = consistency(so3, { truth0: expSO3([0.2, -0.4, 1]), f: (R) => rmul(R, expSO3([0.05, 0.1, -0.03])), h: (R) => [...rotT(R, [0, 0, -1]), ...rotT(R, [1, 0, 0])], Q: Mat.eye(3, 1e-4), R: Mat.eye(6, 4e-4), P0: Mat.eye(3, 0.02), filter, runs: 40, steps: 40 });
    assert.ok(Math.abs(s.nees - 3) < 0.35 && Math.abs(s.nis - 6) < 0.4, `${filter} so3 ${JSON.stringify(s)}`);
    const pts: V3[] = [[2, 0, 0], [0, 2, 0], [0, 0, 2], [-1, -1, 1]];
    const e = consistency(se3, { truth0: expSE3([0.1, 0.2, 0.3, 0, 0, 0]), f: (T: Pose) => pmul(T, expSE3([0, 0.05, 0.02, 0.1, 0, 0])), h: (T) => pts.flatMap((p) => rotT(T.R, sub3(p, T.p))), Q: Mat.diag([1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4]), R: Mat.eye(12, 2.5e-3), P0: Mat.eye(6, 0.01), filter, runs: 15, steps: 25 });
    assert.ok(Math.abs(e.nees - 6) < 0.8 && Math.abs(e.nis - 12) < 0.9, `${filter} se3 ${JSON.stringify(e)}`);
  }
  const m = manifoldMean(so3, [expSO3([0.1, 0, 0]), expSO3([0.5, 0, 0])], [0.5, 0.5]);
  near(logSO3(m), [0.3, 0, 0], 1e-10);
});

const imuRun = (n: number, dt: number, bg: V3, ba: V3, sg = 0, sa = 0): { gyro: V3[]; accel: V3[]; x: NavState[] } => {
  let x: NavState = { R: expSO3([0.1, 0.2, 0.3]), v: [1, 0, 0.2], p: [0, 0, 0], bg, ba };
  const gyro: V3[] = [], accel: V3[] = [], xs = [x];
  for (let k = 0; k < n; k++) {
    const t = k * dt, w: V3 = [0.6 * Math.sin(2 * t), 0.4 * Math.cos(3 * t), 0.5], a: V3 = [Math.sin(t), 0.5 * Math.cos(2 * t), 0.2], f = rotT(x.R, [a[0], a[1], a[2] + 9.81]);
    gyro.push([0, 1, 2].map((i) => w[i] + bg[i] + (sg / Math.sqrt(dt)) * rng.normal()) as V3);
    accel.push([0, 1, 2].map((i) => f[i] + ba[i] + (sa / Math.sqrt(dt)) * rng.normal()) as V3);
    x = navStep(x, [w[0] + bg[0], w[1] + bg[1], w[2] + bg[2]], [f[0] + ba[0], f[1] + ba[1], f[2] + ba[2]], dt);
    xs.push(x);
  }
  return { gyro, accel, x: xs };
};
test('preintegration: exact against step-by-step integration, bias Jacobians, Monte-Carlo covariance', () => {
  const bg: V3 = [0.02, -0.01, 0.03], ba: V3 = [0.1, 0.05, -0.08], r = imuRun(200, 5e-3, bg, ba), p = new Preintegrated(bg, ba);
  r.gyro.forEach((g, i) => p.add(g, r.accel[i], 5e-3));
  const e = p.predict(r.x[0]), last = r.x[200];
  near(e.p, last.p, 1e-10); near(e.v, last.v, 1e-10); near(e.R, last.R, 1e-10);
  near(p.residual(r.x[0], last), new Array<number>(9).fill(0), 1e-9);
  const at = (d: ArrayLike<number>): number[] => { const q = new Preintegrated([bg[0] + d[0], bg[1] + d[1], bg[2] + d[2]], [ba[0] + d[3], ba[1] + d[4], ba[2] + d[5]]); r.gyro.forEach((g, i) => q.add(g, r.accel[i], 5e-3)); return [...logSO3(rmul(rT(p.dR), q.dR)), ...q.dv, ...q.dp]; };
  const J = numJac(at, new Float64Array(6), 1e-5);
  near(J.block(0, 0, 3, 3).d, p.JRg.d, 1e-6); near(J.block(3, 0, 3, 3).d, p.Jvg.d, 1e-6); near(J.block(3, 3, 3, 3).d, p.Jva.d, 1e-6); near(J.block(6, 0, 3, 3).d, p.Jpg.d, 1e-6); near(J.block(6, 3, 3, 3).d, p.Jpa.d, 1e-6);
  const N = 600, S = new Mat(9, 9), sg = 0.01, sa = 0.05, q0 = new Preintegrated([0, 0, 0], [0, 0, 0], sg, sa), clean = imuRun(60, 0.01, [0, 0, 0], [0, 0, 0]);
  clean.gyro.forEach((g, i) => q0.add(g, clean.accel[i], 0.01));
  for (let k = 0; k < N; k++) {
    const n = imuRun(60, 0.01, [0, 0, 0], [0, 0, 0], sg, sa), q = new Preintegrated();
    n.gyro.forEach((g, i) => q.add(g, n.accel[i], 0.01));
    const d = [...logSO3(rmul(rT(q0.dR), q.dR)), ...sub3(q.dv, q0.dv), ...sub3(q.dp, q0.dp)];
    for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) S.add(i, j, (d[i] * d[j]) / N);
  }
  for (let i = 0; i < 9; i++) close(S.at(i, i) / q0.cov.at(i, i), 1, 0.25, `variance ${i}`);
});

test('inertial error-state filter: analytic transition, and consistent NEES with position fixes', () => {
  const x: NavState = { R: expSO3([0.3, 0.1, -0.5]), v: [1, 2, 3], p: [0, 0, 1], bg: [0.01, 0, 0.02], ba: [0.1, 0, 0] }, g: V3 = [0.3, -0.2, 0.5], a: V3 = [0.4, 1, 9.5], dt = 0.01;
  const F = numJac((d) => navManifold.minus(navStep(navManifold.plus(x, d), g, a, dt), navStep(x, g, a, dt)), new Float64Array(15));
  const P0 = new Mat(15, 15, rng.vec(225)), P = P0.mul(P0.T);
  near(imuPredict({ x, P }, g, a, dt, { gyro: 0, accel: 0, gyroWalk: 0, accelWalk: 0 }).P.d, F.mul(P).mul(F.T).d, 1e-5);
  const noise = { gyro: 0.005, accel: 0.05, gyroWalk: 1e-4, accelWalk: 1e-3 }, d = [0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.05, 0.05, 0.05];
  let s = 0, n = 0;
  for (let run = 0; run < 12; run++) {
    const bg = rng.gauss(3, 0.01) as V3, ba = rng.gauss(3, 0.05) as V3, r = imuRun(200, dt, bg, ba, noise.gyro, noise.accel);
    let b: Belief<NavState> = { x: navManifold.plus({ ...r.x[0], bg: [0, 0, 0], ba: [0, 0, 0] }, d.map((v, i) => (i < 9 ? v * rng.normal() : 0))), P: Mat.diag(d.map((v) => v * v)) };
    for (let k = 0; k < 200; k++) {
      b = imuPredict(b, r.gyro[k], r.accel[k], dt, noise);
      if (k % 10 === 9) { b = ekfUpdate(navManifold, b, (y) => y.p, r.x[k + 1].p.map((v) => v + 0.05 * rng.normal()), Mat.eye(3, 0.0025)); s += nees(navManifold, b, r.x[k + 1]); n++; }
    }
  }
  assert.ok(s / n > 11 && s / n < 20, `NEES ${s / n} for 15 degrees of freedom`);
});

test('particle filter localises globally from ranges', () => {
  const pf = new ParticleFilter(rng, 3000, (r) => [r.range(0, 8), r.range(0, 8), r.range(-Math.PI, Math.PI)]), marks = [[0, 0], [8, 0], [2, 7]];
  let t: P2 = [2, 2, 0.4];
  for (let k = 0; k < 30; k++) {
    t = mul2(t, [0.15, 0, 0.05]);
    const z = marks.map(([a, b]) => Math.hypot(a - t[0], b - t[1]) + 0.1 * rng.normal());
    pf.predict([0.15, 0, 0.05], [0.02, 0.01, 0.02]);
    pf.update((p) => -0.5 * marks.reduce((s, [a, b], i) => s + ((Math.hypot(a - p[0], b - p[1]) - z[i]) / 0.15) ** 2, 0));
  }
  const m = pf.mean();
  assert.ok(Math.hypot(m[0] - t[0], m[1] - t[1]) < 0.2 && Math.abs(between2(t, m)[2]) < 0.25, `${m} vs ${t}`);
  close(pf.w.reduce((a, b) => a + b, 0), 1, 1e-9);
});

const ring = (n: number, noise: number): { truth: P2[]; z: { a: number; b: number; m: P2 }[] } => {
  const truth: P2[] = [];
  let p: P2 = [0, 0, 0];
  for (let i = 0; i < n; i++) { truth.push(p); p = mul2(p, [1, 0, (2 * Math.PI) / n]); }
  const z: { a: number; b: number; m: P2 }[] = [];
  const add = (a: number, b: number): void => { const d = between2(truth[a], truth[b]); z.push({ a, b, m: [d[0] + noise * rng.normal(), d[1] + noise * rng.normal(), d[2] + noise * rng.normal()] }); };
  for (let i = 0; i + 1 < n; i++) add(i, i + 1);
  add(n - 1, 0);
  for (let i = 0; i + 7 < n; i += 5) add(i, i + 7);
  return { truth, z };
};
test('factor graph: Jacobians, recovery, agreement of GN, LM and a dense solve; marginals', () => {
  const W = sqrtInfo(Mat.diag([0.01, 0.02, 0.005])), g = new Graph();
  nearW(W);
  const { truth, z } = ring(30, 0);
  for (const t of truth) g.addVariable(se2, mul2(t, [0.3 * rng.normal(), 0.3 * rng.normal(), 0.1 * rng.normal()]));
  g.add(prior(0, se2, truth[0], Mat.eye(3, 100)));
  for (const e of z) g.add(between(e.a, e.b, e.m, W));
  for (const f of g.factors.slice(1, 6)) { const J = g.linearize(f).J, N = g.linearize({ ...f, jacobians: undefined }).J; J.forEach((A, i) => near(A.d, N[i].d, 1e-5)); }
  const r = g.optimize();
  assert.ok(r.cost < 1e-12 && r.converged);
  (g.values as P2[]).forEach((v, i) => near([v[0] - truth[i][0], v[1] - truth[i][1], between2(truth[i], v)[2]], [0, 0, 0], 1e-6));
  const { H } = g.normal(), n = g.dim, D = new Mat(n, n);
  H.cols.forEach((c, j) => c.forEach((v, i) => { D.set(i, j, v); D.set(j, i, v); }));
  near(g.marginal(12).d, spdInverse(D).block(36, 36, 3, 3).d, 1e-8);
  // robust kernel ignores one gross outlier
  g.add(between(3, 20, [5, 5, 1], W, 1));
  g.optimize();
  const worst = Math.max(...(g.values as P2[]).map((v, i) => Math.hypot(v[0] - truth[i][0], v[1] - truth[i][1])));
  assert.ok(worst < 0.1, `outlier moved the graph by ${worst}`);
});
function nearW(W: Mat): void { near(W.T.mul(W).mul(Mat.diag([0.01, 0.02, 0.005])).d, Mat.eye(3).d, 1e-12); }

test('incremental smoothing equals batch optimisation and costs less per step', () => {
  const { truth, z } = ring(60, 0.02), W = sqrtInfo(Mat.eye(3, 4e-4)), inc = new Incremental(25), batch = new Graph();
  inc.addVariable(se2, truth[0]); inc.update([prior(0, se2, truth[0], Mat.eye(3, 100))]);
  let small = 0, big = 0;
  for (let i = 1; i < 60; i++) {
    const odo = z.find((e) => e.a === i - 1 && e.b === i) as { m: P2 };
    inc.addVariable(se2, mul2(inc.graph.values[i - 1] as P2, odo.m));
    inc.update([between(i - 1, i, odo.m, W), ...z.filter((e) => e.b === i && e.a !== i - 1).map((e) => between(e.a, e.b, e.m, W))]);
    if (i > 40) { if (inc.work > 2000) big = Math.max(big, inc.work); else small = Math.max(small, inc.work); }
  }
  const last = z.filter((e) => e.b === 0).map((e) => between(e.a, e.b, e.m, W));
  inc.update(last);
  for (let k = 0; k < 6; k++) inc.relinearize();
  (inc.graph.values as P2[]).forEach((v) => batch.addVariable(se2, v));
  for (const f of inc.graph.factors) batch.add(f);
  batch.optimize({ method: 'gn', maxIter: 15 });
  (inc.graph.values as P2[]).forEach((v, i) => near(v, batch.values[i] as P2, 1e-4)); // both stop short of the exact optimum, by an amount that depends on the platform; the noise is 2e-2
  assert.ok(small > 0 && big > 4 * small, `incremental ${small}, refactor ${big}`);
  // smoother error is statistically plausible: chi-square of the residual near its degrees of freedom
  const dof = 3 * z.length - 3 * 59, chi = 2 * batch.cost();
  assert.ok(Math.abs(chi - dof) < 4 * Math.sqrt(2 * dof), `chi2 ${chi} for ${dof}`);
});

test('raycasting and scan matching recover known motions', () => {
  close(raycast([[2, -1, 2, 1]], 0, 0, 0, 10), 2, 1e-12); close(raycast([[2, -1, 2, 1]], 0, 0, Math.PI / 6, 10), 10, 0);
  const walls = floorPlan();
  let worst = 0;
  for (let t = 0; t < 30; t++) {
    const a: P2 = [rng.range(1.2, 2.6), rng.range(1, 10), rng.range(-3, 3)], d: P2 = [rng.range(-0.4, 0.4), rng.range(-0.2, 0.2), rng.range(-0.2, 0.2)], b = mul2(a, d);
    const m = match(scan(walls, a, { noise: 0.01, rng }), scan(walls, b, { noise: 0.01, rng }), [0, 0, 0]);
    worst = Math.max(worst, Math.hypot(m.pose[0] - d[0], m.pose[1] - d[1]));
  }
  assert.ok(worst < 0.06, `worst ${worst}`);
});

test('SLAM: loop closure pulls the trajectory onto the truth', () => {
  const walls = floorPlan(), path = driveLoop(2), r = new Rng(5), odo = odometry(path, r), cov = Mat.diag([4e-4, 1e-4, 7e-5]);
  const full = new Slam2D({ matchOdometry: false }), open = new Slam2D({ matchOdometry: false, closeLoops: false });
  path.forEach((p, i) => { const s = scan(walls, p, { noise: 0.015, rng: r }), d: P2 = i ? odo[i - 1] : [0, 0, 0]; full.add(d, s, p, cov); open.add(d, s, p, cov); });
  assert.ok(full.loops.length > 5, `${full.loops.length} loops`);
  assert.ok(open.error() > 0.8 && full.error() < 0.2 && full.error() < open.error() / 6, `with loops ${full.error()}, without ${open.error()}`);
  close(open.error(), open.odomError(), 1e-9);
  for (const l of full.loops) { const t = between2(path[l.a], path[l.b]); assert.ok(Math.hypot(t[0], t[1]) < 4, 'no false closure'); }
});

test('calibration: hand-eye and joint offsets', () => {
  const X = expSE3([0.3, -0.7, 0.2, 0.05, 0.02, 0.1]), base = expSE3([0, 0, 1, 1, 2, 0]), hand = Array.from({ length: 8 }, () => expSE3(rng.vec(6, 1)));
  const cam = hand.map((h) => pmul(pinvert(pmul(h, X)), base)), A = motions(hand), B = motions(cam.map(pinvert));
  const est = handEye(A, B);
  assert.ok(rotationGap(est, X) < 1e-9); near(est.p, X.p, 1e-9);
  const noisy = handEye(A, B.map((b) => pmul(b, expSE3(rng.gauss(6, 1e-3)))));
  assert.ok(rotationGap(noisy, X) < 5e-3 && Math.hypot(...sub3(noisy.p, X.p)) < 1e-2);
  assert.throws(() => handEye([expSE3([0.5, 0, 0, 0, 0, 0])], [expSE3([0.5, 0, 0, 0, 0, 0])]));
  const m = compile(arm6rSpec()), off = [0, 0.02, -0.03, 0.01, 0.015, 0], tool: V3 = [0.01, 0.02, -0.01], qs = Array.from({ length: 40 }, () => rng.vec(6, 1.5));
  const meas = qs.map((q): V3 => { const T = framePose(m, q.map((x, i) => x + off[i]), 'tool'), d = rot(T.R, tool); return [T.p[0] + d[0] + 1e-4 * rng.normal(), T.p[1] + d[1] + 1e-4 * rng.normal(), T.p[2] + d[2] + 1e-4 * rng.normal()]; });
  const c = calibrateOffsets(m, 'tool', qs, meas);
  near(c.offsets.slice(0, 5), off.slice(0, 5), 3e-3); assert.ok(c.rms < 3e-4);
  assert.equal(dot(c.observable.map(Number), [0, 1, 1, 1, 1, 0]) >= 4, true);
});
