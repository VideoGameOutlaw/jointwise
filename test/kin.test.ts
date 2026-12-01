import test from 'node:test';
import assert from 'node:assert/strict';
import { Mat, inverse } from '../src/math/linalg.ts';
import { expSO3, logSO3, rmul, rT, type V3 } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { compile, framePose, frameOf } from '../src/model/model.ts';
import { pendulum, planarHand } from '../src/model/robots.ts';
import { parseUrdf, parseXml } from '../src/model/urdf.ts';
import { frameJacobian, kinematics, rnea, crba } from '../src/dyn/dynamics.ts';
import { arm6rSpec, defaultArm, fk6r, ik6r } from '../src/kin/ik6r.ts';
import { manipulability, operationalInertia, posture, solveIK, solveIKAll, staticTorque } from '../src/kin/ik.ts';
import { close, near } from './util.ts';

const rng = new Rng(21), arm = compile(arm6rSpec());

test('analytic 6R: 500 round trips, every branch reaches the target, the generating pose is among them', () => {
  let eight = 0;
  for (let t = 0; t < 500; t++) {
    const q = rng.vec(6, 3.1), T = fk6r(defaultArm, q), sols = ik6r(defaultArm, T);
    if (sols.length === 8) eight++;
    assert.ok(sols.length >= 2 && sols.length <= 8);
    for (const s of sols) {
      const F = fk6r(defaultArm, s.q);
      near(F.p, T.p, 1e-9); assert.ok(Math.hypot(...logSO3(rmul(rT(F.R), T.R))) < 1e-7);
      near(framePose(arm, s.q, 'tool').p, T.p, 1e-9);
    }
    assert.ok(sols.some((s) => s.q.every((x, i) => Math.abs(Math.sin((x - q[i]) / 2)) < 1e-5)), 'generating pose recovered');
    for (let i = 0; i < sols.length; i++) for (let j = 0; j < i; j++) assert.ok(sols[i].q.some((x, k) => Math.abs(Math.sin((x - sols[j].q[k]) / 2)) > 1e-7), 'distinct');
  }
  assert.ok(eight > 100, `eight-solution poses: ${eight}`);
});

test('analytic 6R: the branch count agrees with multi-start numerical IK', () => {
  const free = arm6rSpec();
  free.joints.forEach((j) => { delete j.lower; delete j.upper; });
  const m = compile(free);
  for (let t = 0; t < 6; t++) {
    const q = rng.vec(6, 2.5), T = fk6r(defaultArm, q);
    assert.equal(solveIKAll(m, 'tool', T, { restarts: 260, seed: t + 1 }).length, ik6r(defaultArm, T).length);
  }
});

test('analytic 6R: limits, unreachable targets, singular wrist', () => {
  const lower = [-3, -3.1, -2.8, -3.1, -2.2, -3.14], upper = [3, 1.2, 2.8, 3.1, 2.2, 3.14];
  for (let t = 0; t < 100; t++) for (const s of ik6r(defaultArm, fk6r(defaultArm, rng.vec(6, 1)), { lower, upper })) s.q.forEach((x, i) => assert.ok(x >= lower[i] - 1e-9 && x <= upper[i] + 1e-9));
  assert.equal(ik6r(defaultArm, { R: expSO3([0, 0, 0]), p: [3, 0, 0] }).length, 0);
  const T = fk6r(defaultArm, [0.3, -0.5, 0.9, 0.2, 0, 0.4]), s = ik6r(defaultArm, T);
  assert.ok(s.some((x) => x.singular));
  s.forEach((x) => near(fk6r(defaultArm, x.q).p, T.p, 1e-9));
});

test('damped least squares respects limits and uses the null space', () => {
  let ok = 0;
  for (let t = 0; t < 60; t++) {
    const q = Float64Array.from(arm.bodies.slice(1).map((b) => rng.range(b.lower * 0.8, b.upper * 0.8))), T = framePose(arm, q, 'tool');
    const r = solveIK(arm, 'tool', T, q.map((x) => x + rng.range(-0.4, 0.4)), { maxIter: 400 });
    arm.bodies.slice(1).forEach((b, i) => assert.ok(r.q[i] >= b.lower - 1e-12 && r.q[i] <= b.upper + 1e-12));
    if (r.ok) { ok++; near(framePose(arm, r.q, 'tool').p, T.p, 1e-8); }
  }
  assert.ok(ok >= 50, `${ok}/60 converged`);
  // a 4-link planar arm has spare freedom: the posture objective reduces the distance without losing the target
  const chain = compile(pendulum(4, 0.4)), T = framePose(chain, [0.4, 0.5, 0.3, 0.2], 'tip'), ref = [0.9, 0, 0, 0.6];
  const plain = solveIK(chain, 'tip', T, [0.1, 0.1, 0.1, 0.1], { positionOnly: true }), biased = solveIK(chain, 'tip', T, plain.q, { positionOnly: true, nullObjective: posture(chain, ref, 0.2), maxIter: 300, tol: 1e-9 });
  assert.ok(plain.ok);
  const d = (q: ArrayLike<number>): number => Math.hypot(...ref.map((r, i) => r - q[i]));
  assert.ok(biased.error < 1e-6 && d(biased.q) <= d(plain.q) + 1e-9);
});

test('manipulability closed form for a planar 2R arm, static duality, operational inertia', () => {
  const m = compile(planarHand()), q = [0.3, 0.8, 0, 0];
  const J = frameJacobian(m, kinematics(m, q), frameOf(m, 'a-tip')).block(3, 0, 2, 2);
  const det = J.at(0, 0) * J.at(1, 1) - J.at(0, 1) * J.at(1, 0);
  close(Math.abs(det), 0.08 * 0.08 * Math.sin(0.8), 1e-12);
  const mm = manipulability(arm, [0.1, -0.6, 1, 0.2, 0.7, 0], 'tool');
  assert.ok(mm.w > 0 && mm.condition > 1);
  assert.ok(manipulability(arm, [0.1, -0.6, 1, 0.2, 0, 0], 'tool').w < 1e-7, 'wrist singularity');
  const qa = rng.vec(6, 1), k = kinematics(arm, qa), Jt = frameJacobian(arm, k, frameOf(arm, 'tool')), w = rng.vec(6, 5), p = framePose(arm, qa, 'tool').p;
  const ext = arm.bodies.map((b) => (b.name === 'hand' ? [w[0] + p[1] * w[5] - p[2] * w[4], w[1] + p[2] * w[3] - p[0] * w[5], w[2] + p[0] * w[4] - p[1] * w[3], w[3], w[4], w[5]] : null));
  const z = new Float64Array(6), a = rnea(arm, qa, z, z), b = rnea(arm, qa, z, z, ext);
  near(staticTorque(Jt, w), a.map((x, i) => x - b[i]), 1e-9);
  const L = operationalInertia(Jt, crba(arm, qa)), Mi = inverse(crba(arm, qa));
  near(Jt.mul(Mi).mul(Jt.T).mul(L).d, Mat.eye(6).d, 1e-7);
});

const URDF = `<?xml version="1.0"?><!-- two joints --><robot name="two &amp; half">
 <link name="base"/><link name="a"><inertial><origin xyz="0 0 0.1" rpy="0 0 1.5707963267948966"/><mass value="2"/><inertia ixx="1" iyy="2" izz="2.5" ixy="0.1"/></inertial>
 <collision><origin xyz="0 0 .2"/><geometry><box size="1 2 3"/></geometry></collision><collision><geometry><mesh filename="x.stl"/></geometry></collision></link>
 <link name="b"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1"/></inertial></link>
 <joint name="j1" type="continuous"><parent link="base"/><child link="a"/><axis xyz="0 0 2"/></joint>
 <joint name="j2" type="prismatic"><parent link="a"/><child link="b"/><origin xyz="1 0 0"/><limit lower="-1" upper="1" effort="3" velocity="1"/><dynamics damping="0.5"/></joint></robot>`;

test('URDF subset: values, rotated inertia, warnings, errors', () => {
  const { spec, warnings } = parseUrdf(URDF), m = compile(spec);
  assert.equal(spec.name, 'two & half');
  assert.deepEqual([m.nv, warnings.length], [2, 1]);
  near(m.bodies[1].Ic, [2, -0.1, 0, -0.1, 1, 0, 0, 0, 2.5], 1e-12);
  near(m.bodies[1].axis, [0, 0, 1], 1e-15);
  near(m.bodies[2].axis, [1, 0, 0], 1e-15);
  assert.equal(m.bodies[2].damping, 0.5);
  for (const bad of ['<robot', '<robot></robt>', '<a/>', '<robot><link/></robot>', URDF.replace('value="2"', 'value="two"'), URDF.replace('type="prismatic"', 'type="planar"'), URDF.replace('<child link="b"/>', '<child link="zz"/>'), '<robot><!DOCTYPE x></robot>', '<robot a="1" a="2"/>', '<robot>&bad;</robot><x/>', ''])
    assert.throws(() => compile(parseUrdf(bad).spec), /Error|XML|robot|link|mass|type|missing|unknown/, bad.slice(0, 40));
});

test('parser fuzzing: 4000 mutated documents either parse or raise a ModelError', () => {
  let parsed = 0, refused = 0;
  for (let t = 0; t < 4000; t++) {
    const c = [...URDF];
    for (let k = 0; k <= rng.int(4); k++) {
      const i = rng.int(c.length), r = rng.int(4);
      if (r === 0) c.splice(i, 1 + rng.int(20));
      else if (r === 1) c[i] = String.fromCharCode(32 + rng.int(95));
      else if (r === 2) c.splice(i, 0, ...'<>/"=-&'.split('').slice(rng.int(6)));
      else c.length = Math.max(1, i);
    }
    const s = c.join('');
    try { compile(parseUrdf(s).spec); parsed++; } catch (e) { assert.equal((e as Error).name === 'Error' && (e as Error).constructor.name, 'ModelError', `${(e as Error).stack}\n${s}`); refused++; }
  }
  assert.ok(parsed > 50 && refused > 1000, `${parsed} parsed, ${refused} refused`);
  for (const bad of [null, {}, { name: 'x' }, { name: 'x', links: [], joints: [] }, { name: 'x', links: [{ name: 'a' }, { name: 'b' }], joints: [] }, { name: 'x', links: [{ name: 'a', mass: -1 }], joints: [] }, { name: 'x', links: [{ name: 'a' }, { name: 'b' }], joints: [{ name: 'j', type: 'toString', parent: 'a', child: 'b' }] }, { name: 'x', links: [{ name: 'a' }, { name: 'b' }], joints: [{ name: 'j', type: 'revolute', parent: 'a', child: 'b', axis: [0, 0, 0] }] }])
    assert.throws(() => compile(bad as never), (e: Error) => e.constructor.name === 'ModelError');
  assert.throws(() => parseXml('<a>'.repeat(5000)));
});

test('deeply offset frames: the numerical solver reaches a known point', () => {
  const m = compile(pendulum(3, 0.5)), target: V3 = [0.6, 0, -0.9];
  const r = solveIK(m, 'tip', { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p: target }, [0.1, 0.2, 0.3], { positionOnly: true });
  assert.ok(r.ok); near(framePose(m, r.q, 'tip').p, target, 1e-8);
});
