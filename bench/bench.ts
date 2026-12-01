/** Timings on the machine at hand. Prints a Markdown table; median of several batches. */
import { cpus } from 'node:os';
import { Mat } from '../src/math/linalg.ts';
import { Rng } from '../src/math/rng.ts';
import { compile, randomConfig } from '../src/model/model.ts';
import { CATALOG, quadruped, randomTree } from '../src/model/robots.ts';
import { aba, crba, rnea } from '../src/dyn/dynamics.ts';
import { abaDerivatives } from '../src/dyn/derivatives.ts';
import { defaultArm, fk6r, ik6r } from '../src/kin/ik6r.ts';
import { proximity, type Convex } from '../src/plan/gjk.ts';
import { Scene } from '../src/plan/scene.ts';
import { dubins, reedsShepp } from '../src/plan/curves.ts';
import { rrtConnect, type Space } from '../src/plan/sampling.ts';
import { cbs, type Cell } from '../src/plan/cbs.ts';
import { kinematicRows, Spline, toppra } from '../src/plan/toppra.ts';
import { solveQP } from '../src/opt/qp.ts';
import { care } from '../src/ctl/lqr.ts';
import { Walker } from '../src/ctl/wbc.ts';
import { driveLoop, floorPlan, match, odometry, scan, Slam2D } from '../src/est/slam2d.ts';
import { expSO3, mul2 } from '../src/math/lie.ts';

const rng = new Rng(1), rows: string[] = [];
let sink = 0;
function bench(name: string, f: () => unknown, batch: number, reps = 7): void {
  for (let i = 0; i < batch; i++) f();
  const t: number[] = [];
  for (let r = 0; r < reps; r++) { const a = performance.now(); for (let i = 0; i < batch; i++) sink += f() ? 1 : 0; t.push((performance.now() - a) / batch); }
  const m = t.sort((a, b) => a - b)[reps >> 1];
  rows.push(`| ${name} | ${m >= 1 ? `${m.toFixed(2)} ms` : `${(m * 1000).toFixed(1)} us`} |`);
}
for (const [label, m] of [['arm, 6 dof', compile(CATALOG.arm())], ['quadruped, 18 dof', compile(quadruped())], ['random tree, 40 bodies', compile(randomTree(rng, 40, ['revolute']))]] as const) {
  const q = randomConfig(m, rng, 1), v = rng.vec(m.nv), a = rng.vec(m.nv), tau = rnea(m, q, v, a);
  bench(`RNEA, ${label}`, () => rnea(m, q, v, a), 500);
  bench(`ABA, ${label}`, () => aba(m, q, v, tau), 500);
  bench(`CRBA, ${label}`, () => crba(m, q), 500);
  bench(`forward-dynamics derivatives, ${label}`, () => abaDerivatives(m, q, v, tau), 60);
}
const T = fk6r(defaultArm, [0.3, -0.5, 0.9, 0.2, 0.7, 0.4]);
bench('analytic 6R IK, all branches', () => ik6r(defaultArm, T), 2000);
const A: Convex = { kind: 'box', h: [0.3, 0.2, 0.1], r: 0 }, I = { R: expSO3([0.3, 0.2, 0.1]), p: [0, 0, 0] as [number, number, number] };
bench('GJK distance, two boxes', () => proximity(A, I, A, { R: expSO3([1, 0, 0]), p: [1, 0.2, 0.3] }), 2000);
bench('GJK + EPA depth, two boxes', () => proximity(A, I, A, { R: expSO3([1, 0, 0]), p: [0.2, 0.1, 0.1] }), 1000);
bench('Dubins curve', () => dubins([0, 0, 0.2], [2, 1, 2]), 5000);
bench('Reeds-Shepp curve', () => reedsShepp([0, 0, 0.2], [2, 1, 2]), 2000);
const arm = compile(CATALOG.arm()), sc = new Scene(arm, [{ shape: { kind: 'box', h: [0.06, 0.06, 0.5], r: 0 }, pose: { R: expSO3([0, 0, 0]), p: [0.5, 0, 0.5] } }, { shape: { kind: 'point', r: 0.12 }, pose: { R: expSO3([0, 0, 0]), p: [0.4, -0.5, 0.9] } }]);
const S: Space = { lo: arm.bodies.slice(1).map((b) => b.lower), hi: arm.bodies.slice(1).map((b) => b.upper), free: (q) => sc.free(q), edge: (a, b) => sc.edgeFree(a, b) };
const ga = [0.9, -0.4, 0.9, 0, 0.3, 0], gb = [-0.9, -0.4, 0.9, 0, 0.3, 0];
let seed = 0;
bench('RRT-Connect, 6-dof arm, certified edges (median over seeds)', () => rrtConnect(S, ga, gb, { seed: ++seed, step: 0.5 }).path, 1, 15);
const sp = new Spline([[0, 0], [1, 0.4], [1.2, 1.5], [0.2, 1.8]]), grid = Array.from({ length: 501 }, (_, i) => (sp.length * i) / 500);
bench('TOPP-RA, 500 grid points, 2 joints', () => toppra(grid, grid.map((s) => kinematicRows(sp.at(s), [1, 1], [2, 2]))).ok, 5);
const walls = new Set([27, 28, 35, 36]), starts: Cell[] = [[0, 0], [7, 0], [0, 7], [7, 7], [3, 0]], goals: Cell[] = [[7, 7], [0, 7], [7, 0], [0, 0], [3, 7]];
bench('CBS, 5 agents, 8x8 grid', () => cbs({ w: 8, h: 8, blocked: (x, y) => walls.has(y * 8 + x) }, starts, goals), 3);
const M = new Mat(30, 30, rng.vec(900)), P = M.mul(M.T).plus(Mat.eye(30)), q = rng.vec(30), G = new Mat(60, 30, rng.vec(1800)), h = new Array<number>(60).fill(1);
bench('interior-point QP, 30 variables, 60 inequalities', () => solveQP({ P, q, G, h }), 10);
const Ac = new Mat(8, 8, rng.vec(64)), Bc = new Mat(8, 2, rng.vec(16));
bench('continuous Riccati, 8 states', () => care(Ac, Bc, Mat.eye(8), Mat.eye(2)), 50);
const w = new Walker(compile(quadruped()), {});
bench('whole-body QP plus contact step, quadruped', () => { w.step(2.5e-3); return true; }, 40);
const fp = floorPlan(), p0: [number, number, number] = [1.8, 2, 0.5], s0 = scan(fp, p0, { noise: 0.01, rng }), s1 = scan(fp, mul2(p0, [0.3, 0.1, 0.1]), { noise: 0.01, rng });
bench('scan match, 180 beams', () => match(s0, s1, [0, 0, 0]), 20);
const path = driveLoop(2);
let rm = 0, od = 0, loops = 0, t0 = performance.now();
for (let k = 1; k <= 10; k++) {
  const r = new Rng(k), odo = odometry(path, r), sl = new Slam2D({ matchOdometry: false });
  path.forEach((p, i) => sl.add(i ? odo[i - 1] : [0, 0, 0], scan(fp, p, { noise: 0.015, rng: r }), p, Mat.diag([4e-4, 1e-4, 7e-5])));
  rm += sl.error() / 10; od += sl.odomError() / 10; loops += sl.loops.length / 10;
}
t0 = performance.now() - t0;
console.log(`${cpus()[0].model}, Node ${process.version}\n\n| Operation | Median |\n| --- | --- |\n${rows.join('\n')}`);
console.log(`\nSLAM over 10 noise seeds (${path.length} keyframes each, ${(t0 / 10).toFixed(0)} ms per run): mean position RMSE ${rm.toFixed(3)} m with ${loops.toFixed(1)} closures, ${od.toFixed(3)} m from odometry alone.`);
if (sink < 0) console.log(sink);
