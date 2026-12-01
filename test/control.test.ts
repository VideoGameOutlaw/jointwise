import test from 'node:test';
import assert from 'node:assert/strict';
import { Mat, dot, eigenvalues, expm, numJac } from '../src/math/linalg.ts';
import { expSO3 } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { compile, frameOf, framePose } from '../src/model/model.ts';
import { quadruped } from '../src/model/robots.ts';
import { arm6rSpec } from '../src/kin/ik6r.ts';
import { aba, centroidal, frameJacobian, kinematics } from '../src/dyn/dynamics.ts';
import { stepRK4, type State } from '../src/dyn/integrators.ts';
import { care, careResidual, dare, dareResidual, lqrContinuous, lqrDiscrete, tvlqr } from '../src/ctl/lqr.ts';
import { ballBarrier, clearanceBarrier, computedTorque, impedance, mpc, safetyFilter } from '../src/ctl/control.ts';
import { Walker } from '../src/ctl/wbc.ts';
import { certifyPlanar, iadd, iclamp, imul, isin, iv, sampledLevel } from '../src/ctl/roa.ts';
import { Scene } from '../src/plan/scene.ts';
import { underactuated } from './helpers.ts';
import { close, near } from './util.ts';

const rng = new Rng(71);

test('Riccati: residuals, stability and symmetry on random systems', () => {
  let worst = 0;
  for (let t = 0; t < 60; t++) {
    const n = 1 + rng.int(6), m = 1 + rng.int(2), A = new Mat(n, n, rng.vec(n * n, 1.5)), B = new Mat(n, m, rng.vec(n * m)), C = new Mat(n, n, rng.vec(n * n)), Q = C.mul(C.T).plus(Mat.eye(n, 0.1)), R = Mat.eye(m, 0.5);
    const X = care(A, B, Q, R), K = lqrContinuous(A, B, Q, R).K;
    worst = Math.max(worst, careResidual(A, B, Q, R, X));
    for (const e of eigenvalues(A.minus(B.mul(K)))) assert.ok(e.re < 0);
    const Y = dare(A, B, Q, R), D = lqrDiscrete(A, B, Q, R).K;
    worst = Math.max(worst, dareResidual(A, B, Q, R, Y));
    for (const e of eigenvalues(A.minus(B.mul(D)))) assert.ok(Math.hypot(e.re, e.im) < 1);
  }
  assert.ok(worst < 1e-7, `worst ${worst}`);
  // scalar closed form: 2ax − x²b²/r + q = 0
  close(care(Mat.rows([[1]]), Mat.rows([[1]]), Mat.rows([[3]]), Mat.rows([[1]])).d[0], 3, 1e-10);
  assert.throws(() => dare(Mat.rows([[2, 0], [0, 2]]), Mat.rows([[1], [0]]), Mat.eye(2), Mat.eye(1)), /stabilisable/);
  // the cost-to-go equals the summed cost of the closed loop
  const A = Mat.rows([[1, 0.1], [0, 1]]), B = Mat.rows([[0], [0.1]]), { K, P } = lqrDiscrete(A, B, Mat.eye(2), Mat.eye(1));
  let x: Float64Array = Float64Array.from([1, 0.4]), J = 0;
  for (let k = 0; k < 2000; k++) { const u = K.mulv(x).map((v) => -v); J += dot(x, x) + dot(u, u); const a = A.mulv(x), b = B.mulv(u); x = a.map((v, i) => v + b[i]); }
  close(J, dot([1, 0.4], P.mulv([1, 0.4])), 1e-8);
  const tv = tvlqr(Array.from({ length: 400 }, () => A), Array.from({ length: 400 }, () => B), Mat.eye(2), Mat.eye(1), Mat.eye(2));
  near(tv.K[0].d, K.d, 1e-9);
});

test('LQR balances cart-poles with one, two and three links from a linearisation of the engine', () => {
  for (const [name, n, kick] of [['cart-pole', 2, 0.15], ['double-cart-pole', 3, 0.03], ['triple-cart-pole', 4, 0.006]] as [string, number, number][]) {
    const { m, f } = underactuated(name), up = new Float64Array(2 * n);
    up[1] = Math.PI; // only the first link is inverted relative to its parent
    const A = numJac((x) => f(x, [0]), up), B = numJac((u) => f(up, u), [0]), { K } = lqrContinuous(A, B, Mat.eye(2 * n), Mat.eye(1, 0.1));
    for (const e of eigenvalues(A.minus(B.mul(K)))) assert.ok(e.re < 0);
    let s: State = { q: up.slice(0, n), v: new Float64Array(n) };
    s.q[1] += kick;
    for (let i = 0; i < 4000; i++) s = stepRK4(m, s, 2e-3, (q, v) => { const t = new Float64Array(n); t[0] = -dot(K.row(0), [...q, ...v].map((x, j) => x - up[j])); return t; });
    near([...s.q, ...s.v], up, 2e-3, name);
  }
});

test('MPC: unconstrained equals LQR; constrained respects limits that LQR breaks', () => {
  const A = Mat.rows([[1, 0.1], [0, 1]]), B = Mat.rows([[0.005], [0.1]]), Q = Mat.eye(2), R = Mat.eye(1, 0.1), { K, P } = lqrDiscrete(A, B, Q, R), p = { A, B, Q, R, Qf: P, N: 15 };
  let x = [2, 0];
  near(mpc(p, x).u[0], K.mulv(x).map((v) => -v), 1e-6);
  assert.ok(Math.abs(K.mulv(x)[0]) > 1);
  for (let k = 0; k < 120; k++) {
    const r = mpc({ ...p, uLo: [-1], uHi: [1], xLo: [-10, -0.8], xHi: [10, 0.8] }, x);
    assert.equal(r.status, 'optimal');
    assert.ok(Math.abs(r.u[0][0]) <= 1 + 1e-6 && r.x.every((s) => Math.abs(s[1]) <= 0.8 + 1e-6));
    const a = A.mulv(x), b = B.mulv(r.u[0]);
    x = [a[0] + b[0], a[1] + b[1]];
  }
  near(x, [0, 0], 1e-2);
});

const arm = compile(arm6rSpec());
test('computed torque gives the designed linear error dynamics; impedance deflects by force over stiffness', () => {
  let s: State = { q: Float64Array.from([0.4, -0.6, 1, 0.2, 0.5, 0]), v: new Float64Array(6) };
  const e0 = [0.2, -0.1, 0.1, 0.1, 0, 0.2], qd = s.q.map((x, i) => x + e0[i]), z = new Float64Array(6), kp = 36, kd = 12; // critically damped, ω = 6
  for (let i = 0; i < 500; i++) s = stepRK4(arm, s, 1e-3, (q, v) => computedTorque(arm, q, v, qd, z, z, { kp, kd }));
  const decay = Math.exp(-3) * (1 + 3);
  near(qd.map((x, i) => x - s.q[i]), e0.map((x) => x * decay), 1e-6);
  const f = frameOf(arm, 'tool'), home = framePose(arm, [0.3, -0.6, 1, 0.2, 0.5, 0], f), K = [20, 20, 20, 800, 800, 800], D = [0.4, 0.4, 0.4, 40, 40, 40], push = [0, 10, 0];
  let t: State = { q: Float64Array.from([0.3, -0.6, 1, 0.2, 0.5, 0]), v: new Float64Array(6) };
  for (let i = 0; i < 6000; i++) t = stepRK4(arm, t, 1e-3, (q, v) => { const u = impedance(arm, q, v, f, home, K, D), j = frameJacobian(arm, kinematics(arm, q), f).tmulv([0, 0, 0, ...push]); return u.map((x, k) => x + j[k]); });
  const p = framePose(arm, t.q, f).p;
  near(p, [home.p[0], home.p[1] + 10 / 800, home.p[2]], 1e-4);
});

test('CBF filters: minimal change, forward invariance for a point mass and for the arm', () => {
  near(safetyFilter([1, 0], [{ a: [-1, 0], b: 0.5 }]).u, [0.5, 0], 1e-6);
  assert.equal(safetyFilter([0.2, 0], [{ a: [-1, 0], b: 0.5 }]).active, false);
  for (let t = 0; t < 20; t++) { // the barrier row is exactly ḧ + (k1 + k2)ḣ + k1 k2 h
    const x = rng.vec(3), w = rng.vec(3), u = rng.vec(3), c = rng.vec(3), h = (s: number): number => x.reduce((z, a, i) => z + (a + s * w[i] + 0.5 * s * s * u[i] - c[i]) ** 2, 0) - 0.25, e = 1e-4;
    const bar = ballBarrier(x, w, c, 0.5, 2, 3);
    close(dot(bar.a, u) + bar.b, (h(e) - 2 * h(0) + h(-e)) / (e * e) + (5 * (h(e) - h(-e))) / (2 * e) + 6 * h(0), 1e-5);
  }
  let p = [-2, 0.1], v = [0, 0];
  for (let i = 0; i < 4000; i++) {
    const u = safetyFilter([2 * (2 - p[0]) - 2.5 * v[0], 2 * (0 - p[1]) - 2.5 * v[1]], [ballBarrier(p, v, [0, 0], 0.6, 4, 4)]).u;
    v = [v[0] + 2e-3 * u[0], v[1] + 2e-3 * u[1]]; p = [p[0] + 2e-3 * v[0], p[1] + 2e-3 * v[1]];
    assert.ok(Math.hypot(...p) > 0.6 - 2e-3, `entered at step ${i}`);
  }
  assert.ok(Math.hypot(p[0] - 2, p[1]) < 0.1, 'reached the goal side');
  const sc = new Scene(arm, [{ shape: { kind: 'point', r: 0.15 }, pose: { R: expSO3([0, 0, 0]), p: [0.6, 0, 0.7] } }], { self: false });
  let q = [0.9, -0.5, 0.8, 0, 0.2, 0], least = Infinity;
  for (let i = 0; i < 300; i++) { const r = safetyFilter([-1, 0, 0, 0, 0, 0], [clearanceBarrier(sc, q, 5, 0.02)], [2, 2, 2, 2, 2, 2]); q = q.map((x, k) => x + 0.01 * r.u[k]); least = Math.min(least, sc.clearance(q)); }
  assert.ok(least > 0.015, `least clearance ${least}`);
});

test('whole-body QP: standing forces carry the weight inside the friction cones', () => {
  const m = compile(quadruped()), w = new Walker(m, { gait: 'stand' });
  for (let i = 0; i < 300; i++) w.step(2e-3);
  assert.ok(w.last?.ok && w.last.dynamicsResidual < 1e-5);
  let fz = 0;
  for (let i = 0; i < 4; i++) { const [x, y, z] = w.last.force.subarray(3 * i, 3 * i + 3); fz += z; assert.ok(Math.hypot(x, y) <= 0.6 * z + 1e-6); }
  const c = centroidal(m, w.state.q, w.state.v);
  close(fz, c.mass * 9.81, 0.5);
  near(w.trunk.p, [0, 0, 0.34], 0.01);
});

test('whole-body QP: the quadruped walks and trots forward without falling, inside torque limits', () => {
  for (const gait of ['walk', 'trot'] as const) {
    const m = compile(quadruped()), w = new Walker(m, { gait, speed: gait === 'trot' ? 0.2 : 0.06, swing: gait === 'trot' ? 0.22 : 0.3, stance: gait === 'trot' ? 0.04 : 0.15 });
    let fails = 0, low = Infinity, tilt = 0;
    const h = 2.5e-3, T = 3;
    for (let i = 0; i < T / h; i++) {
      w.step(h);
      if (!w.last?.ok) fails++;
      low = Math.min(low, w.trunk.p[2]); tilt = Math.max(tilt, Math.acos(Math.min(1, w.trunk.R[8])));
      if (w.last?.ok) assert.ok(w.last.tau.every((x) => Math.abs(x) <= 40 + 1e-4));
    }
    assert.ok(low > 0.28 && tilt < 0.25, `${gait}: height ${low}, tilt ${tilt}, failed QPs ${fails}`);
    const want = w.p.speed * T;
    assert.ok(Math.abs(w.trunk.p[0] - want) < 0.5 * want + 0.06, `${gait} x ${w.trunk.p[0]} vs ${want}`);
    assert.ok(fails < 12, `${gait}: ${fails} failed QPs`);
  }
});

test('region of attraction: sampled level, interval proof, and simulation agree for a torque-limited pendulum', () => {
  // θ measured from upright: θ'' = (g/l) sin θ + u, |u| <= 4
  const A = Mat.rows([[0, 1], [9.81, 0]]), B = Mat.rows([[0], [1]]), { K, P } = lqrContinuous(A, B, Mat.diag([10, 1]), Mat.eye(1)), [k0, k1] = K.d, lim = 4;
  const sat = (u: number): number => Math.max(-lim, Math.min(lim, u)), f = (x: ArrayLike<number>): number[] => [x[1], 9.81 * Math.sin(x[0]) + sat(-k0 * x[0] - k1 * x[1])];
  const rho = sampledLevel(P, (x) => f(x), rng, { max: 200 });
  const cert = certifyPlanar(P, (x, y) => [y, iadd(imul(iv(9.81), isin(x)), iclamp(iadd(imul(iv(-k0), x), imul(iv(-k1), y)), lim))], 1e-3 * rho, 0.9 * rho);
  assert.ok(cert.ok, JSON.stringify(cert));
  const bad = certifyPlanar(P, (x, y) => [y, iadd(imul(iv(9.81), isin(x)), iclamp(iadd(imul(iv(-k0), x), imul(iv(-k1), y)), lim))], 1e-3 * rho, 1.3 * rho);
  assert.ok(!bad.ok && bad.counterexample, 'the proof must fail beyond the sampled level');
  const [cx, cy] = bad.counterexample, g0 = f([cx, cy]);
  assert.ok(2 * dot(P.mulv([cx, cy]), g0) > -1e-3, 'the counterexample is real');
  for (let t = 0; t < 60; t++) {
    const a = rng.range(0, 2 * Math.PI), d = [Math.cos(a), Math.sin(a)], v = dot(d, P.mulv(d)), s = Math.sqrt((0.9 * rho * rng.next()) / v);
    let x = d.map((c) => c * s);
    for (let i = 0; i < 4000; i++) { const g = f(x), m = [x[0] + 1e-3 * g[0], x[1] + 1e-3 * g[1]], g2 = f(m); x = [x[0] + 1e-3 * g2[0], x[1] + 1e-3 * g2[1]]; }
    assert.ok(Math.hypot(...x) < 1e-2);
  }
});

test('discretisation used by the controllers matches the matrix exponential', () => {
  const { m, f } = underactuated('cart-pole'), up = Float64Array.from([0, Math.PI, 0, 0]), A = numJac((x) => f(x, [0]), up), h = 0.01;
  const Ad = numJac((x) => { const s = stepRK4(m, { q: x.slice(0, 2), v: x.slice(2) }, h, () => [0, 0]); return [...s.q, ...s.v]; }, up);
  near(Ad.d, expm(A.scale(h)).d, 1e-6);
  near(aba(m, up.slice(0, 2), [0, 0], [0, 0]), [0, 0], 1e-12);
});
