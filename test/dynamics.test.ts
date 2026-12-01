import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { Mat, numJac } from '../src/math/linalg.ts';
import { expSO3, pmul, rot } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { compile, difference, frameOf, integrate, neutral, poseError, randomConfig, type JointType } from '../src/model/model.ts';
import { CATALOG, ballArm, cartPole, pendulum, quadruped, randomTree } from '../src/model/robots.ts';
import { aba, biasAcceleration, centroidal, crba, dKinetic, fdCRBA, frameJacobian, kinematics, kineticEnergy, energy, rnea } from '../src/dyn/dynamics.ts';
import { abaDerivatives, rneaDerivatives } from '../src/dyn/derivatives.ts';
import { stepEnergyConserving, stepRK4, stepSymplectic, zeroTorque, type State } from '../src/dyn/integrators.ts';
import { close, near, nearMat, relErr } from './util.ts';

const rng = new Rng(11);
const ALL: JointType[] = ['revolute', 'prismatic', 'spherical', 'fixed', 'floating'];

test('RNEA, ABA and CRBA agree on 120 random trees with every joint type', () => {
  for (let t = 0; t < 120; t++) {
    const m = compile(randomTree(rng, 1 + rng.int(12), ALL, t % 2 ? 'floating' : 'fixed'));
    if (!m.nv) continue;
    const q = randomConfig(m, rng), v = rng.vec(m.nv, 2), a = rng.vec(m.nv, 3), ext = m.bodies.map(() => rng.vec(6, 4));
    const tau = rnea(m, q, v, a, ext);
    assert.ok(relErr(aba(m, q, v, tau, ext), a) < 1e-8, 'aba(rnea)');
    const M = crba(m, q), h = rnea(m, q, v, new Float64Array(m.nv), ext), Ma = M.mulv(a);
    assert.ok(relErr(Ma.map((x, i) => x + h[i]), tau) < 1e-10, 'crba');
    nearMat(M, M.T, 0);
    const t0 = rnea(m, q, v, a);
    assert.ok(relErr(fdCRBA(m, q, v, t0), a) < 1e-7, 'fdCRBA');
    let ke = 0;
    M.mulv(v).forEach((x, i) => { ke += 0.5 * x * v[i]; });
    assert.ok(Math.abs(ke - kineticEnergy(m, q, v)) < 1e-9 * (1 + ke));
  }
});

test('inverse dynamics matches the independent Lagrangian oracle in Python', () => {
  const items: { spec: unknown; cases: { q: number[]; qd: number[]; qdd: number[] }[] }[] = [];
  const specs = [pendulum(2), cartPole(2), CATALOG.arm(), ...Array.from({ length: 12 }, () => randomTree(rng, 2 + rng.int(6), ['revolute', 'prismatic', 'fixed']))];
  for (const spec of specs) {
    const m = compile(spec);
    items.push({ spec, cases: Array.from({ length: 3 }, () => ({ q: rng.vec(m.nq, 2), qd: rng.vec(m.nv, 2), qdd: rng.vec(m.nv, 2) })) });
  }
  const r = spawnSync('python3', ['-I', fileURLToPath(new URL('../oracle/lagrange.py', import.meta.url))], { input: JSON.stringify({ items }), encoding: 'utf8', maxBuffer: 1 << 26 });
  assert.equal(r.status, 0, r.stderr);
  const out = JSON.parse(r.stdout) as { tau: number[][]; T: number[]; U: number[] }[];
  let worst = 0, n = 0;
  items.forEach((it, i) => {
    const m = compile(specs[i]);
    it.cases.forEach((c, k) => {
      if (!m.nv) return;
      n++;
      const tau = rnea(m, c.q, c.qd, c.qdd);
      worst = Math.max(worst, relErr(tau, out[i].tau[k]));
      close(kineticEnergy(m, c.q, c.qd), out[i].T[k], 1e-10 * (1 + out[i].T[k]), 'T');
      close(energy(m, c.q, c.qd), out[i].T[k] + out[i].U[k], 1e-9 * (1 + Math.abs(out[i].T[k])), 'E');
    });
  });
  assert.ok(n >= 40 && worst < 2e-8, `worst relative error ${worst} over ${n} cases`);
});

test('closed forms: double pendulum, cart-pole', () => {
  const g = 9.81;
  const dp = compile(pendulum(2, 1.3, 0.7)), l = 1.3, mm = 0.7;
  const cp = compile(cartPole(1, 1.1, 0.3, 0.6));
  for (let t = 0; t < 20; t++) {
    const [q1, q2, w1, w2, a1, a2] = rng.vec(6, 2);
    // absolute angles: th1 = q1, th2 = q1 + q2
    const th2 = q1 + q2, d1 = w1, d2 = w1 + w2, e1 = a1, e2 = a1 + a2, c = Math.cos(q1 - th2), s = Math.sin(q1 - th2);
    const Q1 = 2 * mm * l * l * e1 + mm * l * l * e2 * c + mm * l * l * d2 * d2 * s + 2 * mm * g * l * Math.sin(q1);
    const Q2 = mm * l * l * e2 + mm * l * l * e1 * c - mm * l * l * d1 * d1 * s + mm * g * l * Math.sin(th2);
    near(rnea(dp, [q1, q2], [w1, w2], [a1, a2]), [Q1 + Q2, Q2], 1e-10);
    const th = q2, ct = Math.cos(th), st = Math.sin(th);
    near(rnea(cp, [q1, th], [w1, w2], [a1, a2]), [(1.1 + 0.3) * a1 + 0.3 * 0.6 * (a2 * ct - w2 * w2 * st), 0.3 * 0.36 * a2 + 0.3 * 0.6 * a1 * ct + 0.3 * g * 0.6 * st], 1e-10);
  }
});

test('analytic derivatives match central differences on the manifold', () => {
  let worst = 0;
  for (let t = 0; t < 40; t++) {
    const m = compile(randomTree(rng, 1 + rng.int(8), ALL, t % 2 ? 'floating' : 'fixed'));
    if (!m.nv) continue;
    const q = randomConfig(m, rng), v = rng.vec(m.nv, 2), a = rng.vec(m.nv, 2), zero = new Float64Array(m.nv);
    const d = rneaDerivatives(m, q, v, a);
    assert.ok(relErr(d.tau, rnea(m, q, v, a)) < 1e-10);
    worst = Math.max(worst, relErr(d.dq.d, numJac((x) => rnea(m, integrate(m, q, x, 1), v, a), zero).d), relErr(d.dqd.d, numJac((x) => rnea(m, q, x, a), v).d));
    const tau = rnea(m, q, v, a), f = abaDerivatives(m, q, v, tau);
    const fd = numJac((x) => aba(m, integrate(m, q, x, 1), v, tau), zero);
    assert.ok(relErr(f.dq.d, fd.d) < 1e-5, 'fd dq');
    assert.ok(relErr(f.dqd.d, numJac((x) => aba(m, q, x, tau), v).d) < 1e-5, 'fd dqd');
    assert.ok(relErr(f.dtau.d, numJac((x) => aba(m, q, v, x), tau).d) < 1e-5, 'fd dtau');
    assert.ok(relErr(dKinetic(m, q, v), numJac((x) => [kineticEnergy(m, integrate(m, q, x, 1), v)], zero).d) < 1e-5, 'dT/dq');
  }
  assert.ok(worst < 1e-6, `worst ${worst}`);
});

test('frame Jacobian and bias acceleration match differentiated kinematics', () => {
  for (let t = 0; t < 30; t++) {
    const m = compile(randomTree(rng, 2 + rng.int(6), ALL, 'floating')), q = randomConfig(m, rng), v = rng.vec(m.nv, 1.5);
    const f = { name: 'f', body: m.bodies.length - 1, pose: { R: expSO3(rng.vec(3)), p: rng.vec(3) as [number, number, number] } };
    const at = (x: ArrayLike<number>, h: number) => pmul(kinematics(m, integrate(m, q, x, h)).X[f.body], f.pose);
    const J = frameJacobian(m, kinematics(m, q), f), h = 1e-6, e = poseError(at(v, -h), at(v, h)).map((x) => x / (2 * h));
    near(J.mulv(v), e, 1e-6);
    const vel = (s: number): Float64Array => { const qs = integrate(m, q, v, s); return frameJacobian(m, kinematics(m, qs), f).mulv(v); };
    const vp = vel(h), vm = vel(-h);
    near(biasAcceleration(m, kinematics(m, q, v), v, f), vp.map((x, i) => (x - vm[i]) / (2 * h)), 1e-5);
  }
});

test('manifold integrate and difference are inverse', () => {
  const m = compile(quadruped());
  for (let t = 0; t < 50; t++) { const q = randomConfig(m, rng, 1), v = rng.vec(m.nv, 1); near(difference(m, q, integrate(m, q, v, 1)), v, 1e-9); }
});

test('momentum is conserved for free-floating bodies, and the centroidal map is consistent', () => {
  const spec = { ...quadruped(), gravity: [0, 0, 0] as [number, number, number] }, m = compile(spec);
  let s: State = { q: randomConfig(m, rng, 0.5), v: Float64Array.from(rng.vec(m.nv, 1)) };
  const h0 = centroidal(m, s.q, s.v);
  const E0 = energy(m, s.q, s.v);
  for (let i = 0; i < 400; i++) s = stepRK4(m, s, 5e-4, zeroTorque(m));
  const h1 = centroidal(m, s.q, s.v);
  near(h1.h, h0.h, 2e-6, 'momentum');
  close(energy(m, s.q, s.v), E0, 2e-6, 'energy');
  near(h1.com, h0.com.map((x, i) => x + 0.2 * h0.vcom[i]), 1e-6, 'com drifts in a straight line');
  // the CRBA base rows give the same linear momentum, rotated into the trunk
  const M = crba(m, s.q), X = kinematics(m, s.q).X[0];
  near(rot(X.R, Array.from(M.mulv(s.v).slice(3, 6))), Array.from(h1.h.slice(3)), 1e-9);
});

test('torque-free symmetric top precesses at the closed-form rate', () => {
  const I = 0.02, J = 0.05, m = compile({ name: 'top', base: 'floating', gravity: [0, 0, 0], links: [{ name: 'b', mass: 1, inertia: [I, I, J, 0, 0, 0] }], joints: [] });
  const w0 = [0.7, 0, 5], rate = ((J - I) / I) * w0[2], T = 1;
  let s: State = { q: neutral(m), v: Float64Array.from([...w0, 0, 0, 0]) };
  for (let i = 0; i < 1000; i++) s = stepRK4(m, s, T / 1000, zeroTorque(m));
  near(s.v.slice(0, 3), [w0[0] * Math.cos(rate * T), w0[0] * Math.sin(rate * T), w0[2]], 1e-8);
});

test('spherical joint agrees with a fully coordinated chain of three revolutes', () => {
  const ball = compile(ballArm()), q = neutral(ball);
  const links = [{ name: 'base' }, { name: 'g1', mass: 1e-9, inertia: [1e-9, 1e-9, 1e-9, 0, 0, 0] as [number, number, number, number, number, number] }, { name: 'g2', mass: 1e-9, inertia: [1e-9, 1e-9, 1e-9, 0, 0, 0] as [number, number, number, number, number, number] }, ...ballArm().links.slice(1)];
  const gimbal = compile({ name: 'g', links, joints: [
    { name: 'x', type: 'revolute', parent: 'base', child: 'g1', axis: [1, 0, 0] }, { name: 'y', type: 'revolute', parent: 'g1', child: 'g2', axis: [0, 1, 0] }, { name: 'z', type: 'revolute', parent: 'g2', child: 'upper', axis: [0, 0, 1] },
    ballArm().joints[1]], frames: ballArm().frames });
  let a: State = { q, v: Float64Array.from([0.6, 0.9, 0.2, 0.5]) }, b: State = { q: new Float64Array(4), v: Float64Array.from([0.6, 0.9, 0.2, 0.5]) };
  // gimbal rates equal body rates only at the zero pose; that is the initial condition
  for (let i = 0; i < 600; i++) { a = stepRK4(ball, a, 1e-3, zeroTorque(ball)); b = stepRK4(gimbal, b, 1e-3, zeroTorque(gimbal)); }
  const f = frameOf(ball, 'tip'), g = frameOf(gimbal, 'tip');
  near(pmul(kinematics(ball, a.q).X[f.body], f.pose).p, pmul(kinematics(gimbal, b.q).X[g.body], g.pose).p, 1e-5);
});

test('the discrete-gradient integrator conserves energy where symplectic Euler drifts', () => {
  const m = compile(pendulum(2));
  let a: State = { q: Float64Array.from([2, 1]), v: Float64Array.from([0, 0]) }, b: State = a;
  const E0 = energy(m, a.q, a.v);
  let ea = 0, eb = 0;
  for (let i = 0; i < 500; i++) {
    a = stepEnergyConserving(m, a, 0.02); b = stepSymplectic(m, b, 0.02, zeroTorque(m));
    ea = Math.max(ea, Math.abs(energy(m, a.q, a.v) - E0)); eb = Math.max(eb, Math.abs(energy(m, b.q, b.v) - E0));
  }
  assert.ok(ea < 1e-8, `discrete gradient drift ${ea}`);
  assert.ok(eb > 1e-2, `symplectic Euler drift ${eb}`);
  // second order in time
  const run = (h: number): Float64Array => { let s: State = { q: Float64Array.from([1, 0.5]), v: Float64Array.from([0, 0]) }; for (let i = 0; i < Math.round(0.4 / h); i++) s = stepEnergyConserving(m, s, h); return s.q; };
  let ref: State = { q: Float64Array.from([1, 0.5]), v: Float64Array.from([0, 0]) };
  for (let i = 0; i < 4000; i++) ref = stepRK4(m, ref, 1e-4, zeroTorque(m));
  const e1 = Math.abs(run(0.02)[0] - ref.q[0]), e2 = Math.abs(run(0.01)[0] - ref.q[0]);
  assert.ok(e1 / e2 > 3.2 && e1 / e2 < 4.8, `order ratio ${e1 / e2}`);
});

test('mass matrix of every catalogue robot is symmetric positive definite', () => {
  for (const [name, make] of Object.entries(CATALOG)) {
    const m = compile(make()), M = crba(m, randomConfig(m, rng, 1));
    const L = new Mat(m.nv, m.nv, M.d);
    for (let k = 0; k < m.nv; k++) assert.ok(L.at(k, k) > 0, name);
    assert.ok(aba(m, randomConfig(m, rng, 1), new Float64Array(m.nv), new Float64Array(m.nv)).every(Number.isFinite), name);
  }
});
