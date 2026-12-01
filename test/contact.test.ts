import test from 'node:test';
import assert from 'node:assert/strict';
import { Mat, cholesky } from '../src/math/linalg.ts';
import { Rng } from '../src/math/rng.ts';
import { compile, framePose, integrate, neutral, type RobotSpec, forwardKinematics } from '../src/model/model.ts';
import { fourBar, hopper, pendulum } from '../src/model/robots.ts';
import { energy, kinematics, pointJacobian, potentialEnergy, rnea } from '../src/dyn/dynamics.ts';
import { closeLoops, heldDynamics, lemke, loopError, loopJacobian, solveCone, solvePyramid, stepContact, type ContactPoint, type Plane } from '../src/dyn/contact.ts';
import type { State } from '../src/dyn/integrators.ts';
import { close, near } from './util.ts';

const rng = new Rng(5);
const block: RobotSpec = { name: 'block', base: 'floating', links: [{ name: 'b', mass: 2, inertia: [0.02, 0.02, 0.02, 0, 0, 0] }], joints: [] };
const corners: ContactPoint[] = [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([x, y]) => ({ body: 0, point: [0.1 * x, 0.1 * y, -0.1] }));

test('LCP: Lemke solutions satisfy complementarity on random positive definite problems', () => {
  for (let t = 0; t < 200; t++) {
    const n = 1 + rng.int(5), A = new Mat(n, n, rng.vec(n * n)), M = A.mul(A.T).plus(Mat.eye(n, 0.05)), q = rng.vec(n, 2), z = lemke(M, q);
    assert.ok(z);
    const w = M.mulv(z).map((x, i) => x + q[i]);
    for (let i = 0; i < n; i++) assert.ok(z[i] >= 0 && w[i] > -1e-8 && Math.abs(z[i] * w[i]) < 1e-8);
  }
});

test('a block rests with the right ground force; friction cone holds or slides as Coulomb says', () => {
  const m = compile(block), z = new Float64Array(6);
  for (const method of ['cone', 'pyramid'] as const) {
    for (const [slope, mu, slides] of [[0.3, 0.5, false], [0.5, 0.3, true]] as [number, number, boolean][]) {
      // tilt gravity instead of the ground
      const g = compile({ ...block, gravity: [9.81 * Math.sin(slope), 0, -9.81 * Math.cos(slope)] }), q = neutral(m);
      q[2] = 0.1;
      let s: State = { q, v: new Float64Array(6) };
      const planes: Plane[] = [{ n: [0, 0, 1], d: 0, mu }];
      let fn = 0;
      for (let i = 0; i < 200; i++) { const r = stepContact(g, s, 2e-3, z, corners, planes, { method }); s = r.state; fn = r.active.reduce((a, c) => a + c.impulse[2], 0) / 2e-3; }
      close(fn, 2 * 9.81 * Math.cos(slope), 1e-4, `${method} normal`);
      const a = slides ? 9.81 * (Math.sin(slope) - mu * Math.cos(slope)) : 0;
      close(s.v[3], a * 0.4, slides ? 4e-3 : 1e-4, `${method} slide`);
      assert.ok(Math.abs(s.q[2] - 0.1) < 1e-3);
    }
  }
});

test('cone solver and refined pyramid LCP agree on random sliding contacts', () => {
  for (let t = 0; t < 30; t++) {
    const A = new Mat(3, 6, rng.vec(18)), G = A.mul(A.T).plus(Mat.eye(3, 0.2)), b = Float64Array.from([-1 - rng.next(), ...rng.vec(2)]);
    const P = { G, b, mu: [0.6], nContact: 1, nLoop: 0 }, c = solveCone(P, undefined, 5000, 1e-13), y = solvePyramid(P, 64);
    assert.ok(y && c.residual < 1e-9);
    near(c.p, y, 0.06 * Math.hypot(...c.p));
    const v = G.mulv(c.p).map((x, i) => x + b[i]);
    const ft = Math.hypot(c.p[1], c.p[2]), vt = Math.hypot(v[1], v[2]);
    assert.ok(ft <= 0.6 * c.p[0] + 1e-9);
    if (vt > 1e-6) { close(ft, 0.6 * c.p[0], 1e-8, 'on the cone'); close((c.p[1] * v[1] + c.p[2] * v[2]) / (ft * vt), -1, 1e-6, 'opposes sliding'); }
  }
});

test('held dynamics: constraint acceleration vanishes and contact forces do no work', () => {
  const m = compile(hopper()), s: State = { q: Float64Array.from([0, 0.5, 0.4, -0.8]), v: Float64Array.from([0, 0, 0, 0]) };
  const foot: ContactPoint = { body: m.bodies.findIndex((b) => b.name === 'shank'), point: [0, 0, -0.3] }, tau = Float64Array.from([0, 0, 5, -3]);
  const r = heldDynamics(m, s, tau, [foot]), J = pointJacobian(m, kinematics(m, s.q, s.v), foot.body, foot.point);
  near(J.mulv(r.qdd), [0, 0, 0], 1e-6);
  near(rnea(m, s.q, s.v, r.qdd), J.tmulv(r.force).map((x, i) => x + tau[i]), 1e-8);
});

test('closed loop: the four-bar stays closed, conserves energy, and has one freedom', () => {
  const m = compile(fourBar()), { q, residual } = closeLoops(m, [1.2, -0.6, 1.4]);
  assert.ok(residual < 1e-12);
  const J = loopJacobian(m, kinematics(m, q)), A = J.mul(J.T);
  // rank 2 of 3 rows: the out-of-plane row is zero
  assert.equal(cholesky(A.block(0, 0, 3, 3)), null);
  let s: State = { q, v: new Float64Array(3) };
  // a consistent initial velocity
  const a = J.at(0, 1) * J.at(2, 2) - J.at(0, 2) * J.at(2, 1);
  const v1 = (-J.at(0, 0) * J.at(2, 2) + J.at(2, 0) * J.at(0, 2)) / a, v2 = (-J.at(0, 1) * J.at(2, 0) + J.at(2, 1) * J.at(0, 0)) / a;
  s.v = Float64Array.from([1, v1, v2]);
  near(J.mulv(s.v), [0, 0, 0], 1e-12);
  const E0 = energy(m, s.q, s.v), h = 1e-3, f = (x: State): Float64Array => heldDynamics(m, x, [0, 0, 0], [], 10).qdd;
  for (let i = 0; i < 1500; i++) {
    const k1 = f(s), s2 = { q: integrate(m, s.q, s.v, h / 2), v: s.v.map((x, j) => x + (h / 2) * k1[j]) }, k2 = f(s2);
    s = { q: integrate(m, s.q, s2.v, h), v: s.v.map((x, j) => x + h * k2[j]) };
  }
  assert.ok(Math.hypot(...loopError(m, s.q)) < 1e-5);
  close(energy(m, s.q, s.v), E0, 2e-3 * Math.abs(potentialEnergy(m, s.q)) + 1e-3);
  // the time stepper keeps the loop closed as well
  for (let i = 0; i < 500; i++) s = stepContact(m, s, 1e-3, [0, 0, 0], [], []).state;
  assert.ok(Math.hypot(...loopError(m, s.q)) < 2e-3);
});

test('a dropped hopper lands without sinking and never gains energy', () => {
  const m = compile(hopper()), foot: ContactPoint = { body: m.bodies.findIndex((b) => b.name === 'shank'), point: [0, 0, -0.3] };
  let s: State = { q: Float64Array.from([0, 0.8, 0.4, -0.8]), v: new Float64Array(4) }, E = energy(m, s.q, s.v);
  for (let i = 0; i < 800; i++) {
    s = stepContact(m, s, 1e-3, [0, 0, 0, 0], [foot, { body: 2, point: [0, 0, -0.06] }], [{ n: [0, 0, 1], d: 0, mu: 0.6 }]).state;
    const e = energy(m, s.q, s.v);
    assert.ok(e < E + 0.05, `energy rose at ${i}`);
    E = Math.min(E, e);
    assert.ok(framePose(m, s.q, 'foot').p[2] > -0.005);
  }
  assert.ok(s.q[1] > 0.03 && s.q[1] < 0.5);
});

test('pendulum frames agree with geometry', () => {
  const m = compile(pendulum(2)), X = forwardKinematics(m, [Math.PI / 2, 0]);
  near(X[2].p, [-1, 0, 0], 1e-12);
});
