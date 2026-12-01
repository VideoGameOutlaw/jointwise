import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { run } from '../src/cli/main.ts';
import { Rng } from '../src/math/rng.ts';
import { close, near } from './util.ts';

const dir = new URL('../examples/', import.meta.url);
const VERB: Record<string, string> = { 'ik6r.json': 'solve', 'qp.json': 'solve', 'reeds-shepp.json': 'solve', 'arm-plan.json': 'plan', 'car.json': 'plan', 'mapf.json': 'plan', 'minsnap.json': 'plan', 'posegraph.json': 'estimate', 'slam.json': 'estimate' };
function call(cmd: string, scene: unknown): { code: number; out: Record<string, unknown>; err: string } {
  let o = '', e = '';
  const code = run([cmd, '-', '--compact'], () => (typeof scene === 'string' ? scene : JSON.stringify(scene)), (s) => { o += s; }, (s) => { e += s; });
  let out: Record<string, unknown> = {};
  try { out = JSON.parse(o) as Record<string, unknown>; } catch { /* usage errors print nothing */ }
  return { code, out, err: e };
}
const example = (f: string): string => readFileSync(new URL(f, dir), 'utf8');

test('every example runs; results are right where the answer is known', () => {
  for (const f of readdirSync(dir)) assert.equal(call(VERB[f] ?? 'simulate', example(f)).code, 0, f);
  near(call('solve', example('qp.json')).out.x as number[], [1.4, 1.7], 1e-6);
  assert.equal(call('solve', example('ik6r.json')).out.count, 8);
  const e = call('simulate', example('pendulum-energy.json')).out;
  close(e.energyEnd as number, e.energyStart as number, 1e-8);
  const a = call('plan', example('arm-plan.json')).out;
  assert.ok((a.waypointClearance as number) > 0.005 && (a.timing as { certified: boolean }).certified && (a.timing as { duration: number }).duration > 0);
  const m = call('plan', example('mapf.json')).out;
  assert.equal(m.cost, 15);
  const s = call('estimate', example('slam.json')).out;
  assert.ok((s.rmse as number) < 0.3 * (s.odometryRmse as number));
});

test('numbers through the CLI: pendulum inverse dynamics, LQR, forward dynamics round trip', () => {
  near(call('solve', { problem: 'id', robot: 'pendulum', q: [Math.PI / 2], v: [0], a: [0] }).out.tau as number[], [9.81], 1e-12);
  const tau = call('solve', { problem: 'id', robot: 'arm', q: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], v: [1, 1, 1, 1, 1, 1], a: [1, 2, 3, 4, 5, 6] }).out.tau;
  near(call('solve', { problem: 'fd', robot: 'arm', q: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], v: [1, 1, 1, 1, 1, 1], tau }).out.a as number[], [1, 2, 3, 4, 5, 6], 1e-8);
  near((call('solve', { problem: 'lqr', A: [[1]], B: [[1]], Q: [[3]], R: [[1]] }).out.K as number[][])[0], [3], 1e-9);
});

test('exit codes and messages', () => {
  for (const [cmd, scene] of [['solve', '{'], ['solve', '[]'], ['solve', {}], ['solve', { problem: 'nope' }], ['solve', { problem: 'fk', robot: 'zzz', q: [], frame: 'x' }], ['plan', { problem: 'mapf', map: ['..', '.'], starts: [], goals: [] }], ['plan', { problem: 'arm', robot: 'arm', start: [0], goal: [0] }], ['simulate', { robot: 'pendulum', dt: -1 }], ['solve', { problem: 'qp', P: [[-1]], q: [0] }], ['plan', { problem: 'mapf', map: ['...'], starts: [[0, 0], [0, 0]], goals: [[1, 0], [2, 0]] }], ['estimate', { problem: 'posegraph', poses: [[0, 0, 0]], edges: [{ between: [0, 5], z: [0, 0, 0] }] }], ['fly', {}],
    ['plan', { problem: 'arm', robot: 'arm', start: [0, 1e9, 0, 0, 0, 0], goal: [0, 0, 0, 0, 0, 0] }], ['plan', { problem: 'car', width: 1e9, height: 5, start: [1, 1, 0], goal: [3, 3, 0] }], ['plan', { problem: 'car', width: -4, height: 5, start: [1, 1, 0], goal: [3, 3, 0] }],
    ['plan', { problem: 'arm', robot: 'arm', start: [0, 0, 0, 0, 0, 0], goal: [0, 0, 0, 0, 0, 0], obstacles: [null] }], ['solve', { problem: 'curve', kind: 'dubins', from: [0, 0, 0], to: [1e9, 0, 0], step: 1e-9 }], ['estimate', { problem: 'slam', laps: 1e9 }], ['estimate', { problem: 'posegraph', poses: [[0, 0, 0]], edges: [null] }], ['solve', { problem: 'fk', urdf: '<robot', q: [], frame: 'a' }]] as [string, unknown][]) {
    const r = call(cmd, scene);
    assert.equal(r.code, 2, JSON.stringify(scene)); assert.match(r.err, /^jointwise: .+/);
  }
  assert.equal(call('solve', { problem: 'qp', P: [[1]], q: [0], G: [[1], [-1]], h: [-1, -1] }).code, 1);
  assert.equal(call('solve', { problem: 'curve', kind: 'reeds-shepp', from: [0, 1e308, 0], to: [0, 0, 0] }).code, 1);
  assert.equal(call('simulate', { problem: 'walk', speed: 1e9 }).code, 2);
  assert.equal(call('plan', { problem: 'mapf', map: ['...'], starts: [[0, 0], [2, 0]], goals: [[2, 0], [0, 0]], maxExpand: 10 }).code, 1);
});

test('CLI fuzzing: mutated scenes never escape as an unhandled exception', () => {
  const rng = new Rng(9), names = readdirSync(dir).filter((f) => !/walk|slam|car|arm-plan|energy/.test(f));
  for (let t = 0; t < 400; t++) {
    const f = names[rng.int(names.length)], c = [...example(f)];
    for (let k = 0; k <= rng.int(3); k++) { const i = rng.int(c.length); if (rng.int(2)) c.splice(i, 1 + rng.int(8)); else c[i] = '0-9{}[],"x'[rng.int(10)]; }
    assert.ok([0, 1, 2].includes(call(VERB[f] ?? 'simulate', c.join('')).code));
  }
});

test('the executable reads standard input and reports its exit status', () => {
  const r = spawnSync(process.execPath, [fileURLToPath(new URL('../src/cli/main.ts', import.meta.url)), 'solve', '-'], { input: example('qp.json'), encoding: 'utf8' });
  assert.equal(r.status, 0); assert.match(r.stdout, /"optimal"/);
});
