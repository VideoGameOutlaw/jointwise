import test from 'node:test';
import assert from 'node:assert/strict';
import { type P2, expSO3, wrap } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { compile } from '../src/model/model.ts';
import { arm6rSpec } from '../src/kin/ik6r.ts';
import { trailerAxles, trailerDynamics, rk4, diffDriveStep } from '../src/model/vehicles.ts';
import { Scene } from '../src/plan/scene.ts';
import { bitStar, pathLength, prmStar, rrtConnect, rrtStar, sampleInformed, shortcut, type Space } from '../src/plan/sampling.ts';
import { buildLattice, hybridAStar, latticeAStar, type CarWorld } from '../src/plan/lattice.ts';
import { kinematicRows, pathAt, Spline, toppra, torqueRows, type Row } from '../src/plan/toppra.ts';
import { sst, type ControlSystem } from '../src/plan/kinodynamic.ts';
import { cbs, jointAStar, type Cell, type Grid } from '../src/plan/cbs.ts';
import { close, near } from './util.ts';

const rng = new Rng(51);
// unit-square world with a wall; the shortest path bends round its tip, so the optimum is known
const wall = { x0: 0.45, x1: 0.55, y1: 0.7 };
const clear = (a: number[], b: number[]): boolean => { // exact segment against the closed rectangle
  let t0 = 0, t1 = 1;
  const d = [b[0] - a[0], b[1] - a[1]], clip = (p: number, q: number): boolean => { if (p === 0) return q >= 0; const r = q / p; if (p < 0) t0 = Math.max(t0, r); else t1 = Math.min(t1, r); return t0 <= t1; };
  return !(clip(-d[0], a[0] - wall.x0) && clip(d[0], wall.x1 - a[0]) && clip(-d[1], a[1] + 1) && clip(d[1], wall.y1 - a[1]));
};
const S: Space = { lo: [0, 0], hi: [1, 1], free: (q) => clear(q, q), edge: clear };
const start = [0.2, 0.2], goal = [0.8, 0.2], optimum = 2 * Math.hypot(0.25, 0.5) + 0.1;
const dense = (p: number[][]): boolean => p.slice(1).every((b, i) => Array.from({ length: 400 }, (_, k) => p[i].map((x, d) => x + ((b[d] - x) * k) / 399)).every((q) => !(q[0] >= wall.x0 && q[0] <= wall.x1 && q[1] <= wall.y1)));

test('every sampling planner finds a path that an independent dense checker accepts', () => {
  for (const seed of [1, 2, 3]) {
    const runs = { connect: rrtConnect(S, start, goal, { seed, step: 0.1 }), star: rrtStar(S, start, goal, { seed, step: 0.1, iterations: 1500 }), informed: rrtStar(S, start, goal, { seed, step: 0.1, iterations: 1500, informed: true }), prm: prmStar(S, start, goal, { seed, samples: 500 }), bit: bitStar(S, start, goal, { seed, batch: 100, batches: 8 }) };
    for (const [name, r] of Object.entries(runs)) {
      assert.ok(r.path, name);
      near(r.path[0], start, 0); near(r.path[r.path.length - 1], goal, 1e-12);
      assert.ok(dense(r.path), `${name} dense check`);
      close(pathLength(r.path), r.cost, 1e-9, name);
      assert.ok(r.cost >= optimum - 1e-9, `${name} beat the optimum`);
      if (name !== 'connect') assert.ok(r.cost < optimum * (name === 'prm' ? 1.1 : 1.06), `${name}: ${r.cost} vs ${optimum}`);
      r.history.forEach((h, i) => assert.ok(i === 0 || h.cost < r.history[i - 1].cost));
    }
    const cut = shortcut(S, runs.connect.path as number[][], 200, seed);
    assert.ok(dense(cut) && pathLength(cut) <= runs.connect.cost + 1e-12);
  }
  assert.equal(rrtConnect(S, [0.5, 0.1], goal).path, null);
});

test('informed samples fill the prolate spheroid', () => {
  for (let t = 0; t < 2000; t++) { const a = [0, 0, 1], b = [1, 2, 0], c = 3, x = sampleInformed(rng, a, b, c); assert.ok(Math.hypot(x[0] - a[0], x[1] - a[1], x[2] - a[2]) + Math.hypot(x[0] - b[0], x[1] - b[1], x[2] - b[2]) <= c + 1e-9); }
});

test('arm planning among obstacles: certified edges survive a dense brute-force sweep', () => {
  const m = compile(arm6rSpec()), sc = new Scene(m, [
    { shape: { kind: 'box', h: [0.06, 0.06, 0.5], r: 0 }, pose: { R: expSO3([0, 0, 0]), p: [0.5, 0, 0.5] } },
    { shape: { kind: 'point', r: 0.12 }, pose: { R: expSO3([0, 0, 0]), p: [0.4, -0.5, 0.9] } }]);
  const sp: Space = { lo: m.bodies.slice(1).map((b) => b.lower), hi: m.bodies.slice(1).map((b) => b.upper), free: (q) => sc.free(q), edge: (a, b) => sc.edgeFree(a, b) };
  const a = [0.9, -0.4, 0.9, 0, 0.3, 0], b = [-0.9, -0.4, 0.9, 0, 0.3, 0];
  assert.ok(!sc.edgeFree(a, b));
  const r = rrtConnect(sp, a, b, { seed: 4, step: 0.4 });
  assert.ok(r.path);
  const p = shortcut(sp, r.path, 40);
  for (let i = 1; i < p.length; i++) for (let k = 0; k <= 100; k++) assert.ok(sc.clearanceBrute(p[i].map((x, d) => p[i - 1][d] + (k / 100) * (x - p[i - 1][d]))) > 0);
});

const world: CarWorld = { width: 12, height: 8, free: ([x, y, t]) => [-0.2, 0.3, 0.8].every((s) => { const px = x + s * Math.cos(t), py = y + s * Math.sin(t); return px > 0.3 && py > 0.3 && px < 11.7 && py < 7.7 && !(px > 5 && px < 6 && py < 5.5) && !(px > 8 && px < 8.8 && py > 2.2); }) };
test('hybrid A*: feasible, curvature-bounded, reaches the pose', () => {
  const s: P2 = [1.5, 1.5, 0], g: P2 = [10.5, 6.5, Math.PI / 2], r = hybridAStar(world, s, g, { radius: 1 });
  assert.ok(r);
  const e = r.poses[r.poses.length - 1];
  near([e[0], e[1], wrap(e[2] - g[2])], [g[0], g[1], 0], 1e-5);
  for (let i = 0; i < r.poses.length; i++) {
    assert.ok(world.free(r.poses[i]));
    if (i) { const d = Math.hypot(r.poses[i][0] - r.poses[i - 1][0], r.poses[i][1] - r.poses[i - 1][1]); assert.ok(d < 0.3 && Math.abs(wrap(r.poses[i][2] - r.poses[i - 1][2])) <= d * 1.01 + 1e-6); }
  }
});

test('lattice A* has the same cost as Dijkstra with fewer expansions', () => {
  const L = buildLattice(0.5, 0.9);
  for (const [s, g] of [[[2, 3, 0], [20, 12, 2]], [[2, 12, 0], [13, 3, 6]]] as [[number, number, number], [number, number, number]][]) {
    const a = latticeAStar(world, L, s, g), d = latticeAStar(world, L, s, g, false);
    assert.ok(a && d);
    close(a.length, d.length, 1e-9);
    assert.ok(a.expanded <= d.expanded);
    a.poses.forEach((p) => assert.ok(world.free(p)));
  }
});

test('TOPP-RA closed forms: bang-bang and trapezoid', () => {
  const N = 2000, s = Array.from({ length: N + 1 }, (_, i) => i / N), one = { qs: [2], qss: [0] };
  // the spline is linear: q = 2 s, so L = 2
  close(toppra(s, s.map(() => kinematicRows(one, [100], [3]))).time, 2 * Math.sqrt(2 / 3), 1e-6);
  const v = 1, a = 3, L = 2;
  close(toppra(s, s.map(() => kinematicRows(one, [v], [a]))).time, L / v + v / a, 2e-3);
  // pendulum-like torque limits with gravity: |m u + g| <= tmax on a straight path
  const r = toppra(s, s.map(() => torqueRows([1], [0], [2], [5])));
  const up = 3, dn = 7, x = (2 * up * dn) / (up + dn); // accelerate at 3, brake at 7 over unit length
  close(r.time, Math.sqrt(2 / up - 0) * Math.sqrt(dn / (up + dn)) + Math.sqrt(x) / dn, 2e-3);
});

test('TOPP-RA on curved paths satisfies every limit and beats any scaled uniform timing; matches a brute-force phase search', () => {
  const sp = new Spline([[0, 0], [1, 0.4], [1.2, 1.5], [0.2, 1.8]]), N = 200, s = Array.from({ length: N + 1 }, (_, i) => (sp.length * i) / N);
  const vm = [1.2, 0.9], am = [2, 1.5], rows = s.map((x) => kinematicRows(sp.at(x), vm, am)), r = toppra(s, rows);
  assert.ok(r.ok);
  for (let i = 0; i < N; i++) { const x = r.sdot[i] ** 2; for (const [a, b, c] of rows[i]) assert.ok(a * r.u[i] + b * x + c < 1e-6); }
  // brute force: backward value iteration on a fine grid of x = sdot², linear in u between grid points
  const M = 400, xmax = 4; let V = new Float64Array(M + 1).fill(Infinity); V[0] = 0;
  const D = sp.length / N;
  for (let i = N - 1; i >= 0; i--) {
    const W = new Float64Array(M + 1).fill(Infinity);
    for (let j = 0; j <= M; j++) {
      const x = (j / M) * xmax;
      let lo = -1e9, hi = 1e9, ok = true;
      for (const [a, b, c] of rows[i]) { if (Math.abs(a) < 1e-12) { if (b * x + c > 1e-9) ok = false; } else if (a > 0) hi = Math.min(hi, (-c - b * x) / a); else lo = Math.max(lo, (-c - b * x) / a); }
      if (!ok) continue;
      const a = Math.max(0, Math.ceil(((x + 2 * D * lo) / xmax) * M - 1e-9)), b = Math.min(M, Math.floor(((x + 2 * D * hi) / xmax) * M + 1e-9));
      for (let k = a; k <= b; k++) if (V[k] < Infinity) { const y = (k / M) * xmax, t = (2 * D) / (Math.sqrt(x) + Math.sqrt(y) || 1e-9); if (t + V[k] < W[j]) W[j] = t + V[k]; }
    }
    V = W;
  }
  assert.ok(r.time <= V[0] + 1e-6, `${r.time} vs grid ${V[0]}`);
  close(r.time, V[0], 0.06 * r.time, 'grid search');
  let prev = -1;
  for (let k = 0; k <= 50; k++) { const p = pathAt(r, (r.time * k) / 50); assert.ok(p >= prev); prev = p; }
  close(prev, sp.length, 1e-9);
  assert.equal(toppra([0, 1], [[[0, 0, 1]], [] as Row[]]).ok, false);
});

test('kinodynamic SST: a car with a trailer reaches its goal and replaying the controls reproduces the states', () => {
  const car = { wheelBase: 0.5, hitches: [0.6] };
  const sys: ControlSystem = {
    step: (x, u, dt) => rk4((s) => trailerDynamics(car, s, u), x, dt), uLo: [-0.6, -0.6], uHi: [1, 0.6], lo: [0, 0, -Math.PI, -Math.PI], hi: [5, 3, Math.PI, Math.PI],
    valid: (x) => Math.abs(x[2] - x[3]) < 1.2 && trailerAxles(car, x).every(([a, b]) => a > -0.5 && a < 5 && b > 0 && b < 3 && !(a > 2 && a < 2.4 && b < 1.4)),
    distance: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], 0.4 * wrap(a[2] - b[2]), 0.2 * wrap(a[3] - b[3])),
  };
  const r = sst(sys, [0.8, 0.6, 0, 0], (x) => Math.hypot(x[0] - 4, x[1] - 1) < 0.35, [4, 1, 0, 0], { seed: 3, iterations: 9000, maxSteps: 14, dt: 0.08 });
  assert.ok(r);
  let x = r.states[0], T = 0;
  r.controls.forEach((c, i) => { for (let k = 0; k < Math.round(c.T / 0.08); k++) { x = sys.step(x, c.u, 0.08); assert.ok(sys.valid(x)); } near(x, r.states[i + 1], 1e-9); T += c.T; });
  close(T, r.cost, 1e-9);
  // the trailer constraint: its axle never slips sideways
  const s0 = [0, 0, 0.4, 0.1], d = trailerDynamics(car, s0, [1, 0.3]), h = 1e-6, s1 = s0.map((v, i) => v + h * d[i]), [, p0] = trailerAxles(car, s0), [, p1] = trailerAxles(car, s1);
  close(((p1[0] - p0[0]) * -Math.sin(s0[3]) + (p1[1] - p0[1]) * Math.cos(s0[3])) / h, 0, 1e-5);
  near(diffDriveStep([0, 0, 0], Math.PI / 2 * 0.5, Math.PI / 2 * 1.5, 1, 1), [1, 1, Math.PI / 2], 1e-12);
});

test('CBS equals exhaustive joint-space search on 120 random instances; paths are conflict-free', () => {
  // an agent parked on its goal in a corridor must step aside for a later one
  for (const [map, s, e] of [[['.....', '##.##'], [[0, 0], [3, 0]], [[4, 0], [2, 0]]], [['......', '###.##'], [[0, 0], [2, 0]], [[5, 0], [3, 0]]], [['.......', '###.###', '###.###'], [[0, 0], [3, 0], [1, 0]], [[6, 0], [3, 0], [5, 0]]]] as [string[], Cell[], Cell[]][]) {
    const g: Grid = { w: map[0].length, h: map.length, blocked: (x, y) => map[y][x] === '#' }, best = jointAStar(g, s, e), r = cbs(g, s, e);
    assert.ok(best !== null && r); assert.equal(r.cost, best);
  }
  let solved = 0, none = 0;
  for (let t = 0; t < 120; t++) {
    const w = 3 + rng.int(3), h = 2 + rng.int(3), blocked = new Set<number>();
    for (let k = 0; k < rng.int(w + h); k++) blocked.add(rng.int(w * h));
    const free = Array.from({ length: w * h }, (_, i) => i).filter((i) => !blocked.has(i)), n = 2 + (t % 2);
    if (free.length < n + 1) continue;
    const pick = (): Cell[] => { const f = [...free], o: Cell[] = []; for (let i = 0; i < n; i++) { const c = f.splice(rng.int(f.length), 1)[0]; o.push([c % w, Math.floor(c / w)]); } return o; };
    const g: Grid = { w, h, blocked: (x, y) => blocked.has(y * w + x) }, s = pick(), e = pick(), best = jointAStar(g, s, e), r = best === null ? null : cbs(g, s, e, { maxExpand: 4000 });
    if (best === null) { none++; continue; }
    if (!r) continue; // expansion budget
    solved++;
    assert.equal(r.cost, best, `instance ${t}`);
    const T = Math.max(...r.paths.map((p) => p.length)), at = (i: number, k: number): Cell => r.paths[i][Math.min(k, r.paths[i].length - 1)];
    for (let k = 0; k < T; k++) for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) {
      assert.notDeepEqual(at(i, k), at(j, k));
      if (k) assert.ok(!(String(at(i, k)) === String(at(j, k - 1)) && String(at(j, k)) === String(at(i, k - 1))), 'swap');
    }
  }
  assert.ok(solved > 60, `${solved} solved, ${none} infeasible`);
});

test('informed RRT*: equal ends, and ends outside the sampling box, both finish', () => {
  const free = { lo: [0, 0], hi: [1, 1], free: () => true, edge: () => true };
  assert.deepEqual(rrtStar(free, [0.5, 0.5], [0.5, 0.5], { iterations: 50 }).path, [[0.5, 0.5], [0.5, 0.5]]);
  const r = rrtStar(free, [2, 2], [2.5, 2], { iterations: 200, informed: true, goalBias: 1 });
  assert.ok(r.path && r.cost >= 0.5 - 1e-12);
});
