/** The four CLI verbs as pure functions from a JSON scene to a JSON result. */
import { Mat, eigSym } from '../math/linalg.ts';
import { type P2, type Pose, type V3, mul3, quatFromR } from '../math/lie.ts';
import { compile, frameOf, framePose, integrate, neutral, rpy, type Model, type RobotSpec } from '../model/model.ts';
import { CATALOG } from '../model/robots.ts';
import { parseUrdf } from '../model/urdf.ts';
import { aba, crba, energy, frameJacobian, gravityTorque, kinematics, rnea } from '../dyn/dynamics.ts';
import { stepEnergyConserving, stepRK4, stepSymplectic, type State } from '../dyn/integrators.ts';
import { closeLoops, heldDynamics, loopError, stepContact, type ContactPoint, type Plane } from '../dyn/contact.ts';
import { defaultArm, ik6r, type Arm6R } from '../kin/ik6r.ts';
import { manipulability, solveIK, solveIKAll } from '../kin/ik.ts';
import { Scene, type Obstacle } from '../plan/scene.ts';
import type { Convex } from '../plan/gjk.ts';
import { bitStar, prmStar, rrtConnect, rrtStar, shortcut, type PlanResult, type Space } from '../plan/sampling.ts';
import { dubins, reedsShepp, sampleCurve } from '../plan/curves.ts';
import { hybridAStar, type CarWorld } from '../plan/lattice.ts';
import { cbs, type Cell } from '../plan/cbs.ts';
import { kinematicRows, toppra } from '../plan/toppra.ts';
import { certifiedSpline } from '../opt/certify.ts';
import { allocateTimes, minSnap, snapOf } from '../opt/minsnap.ts';
import { solveQP } from '../opt/qp.ts';
import { lqrContinuous, lqrDiscrete } from '../ctl/lqr.ts';
import { Walker, type WalkParams } from '../ctl/wbc.ts';
import { Graph, between, prior, sqrtInfo } from '../est/graph.ts';
import { se2 } from '../est/filters.ts';
import { driveLoop, floorPlan, odometry, scan, Slam2D } from '../est/slam2d.ts';
import { handEye } from '../est/calibration.ts';
import { Rng } from '../math/rng.ts';

export class UsageError extends Error {}
type Json = Record<string, unknown>;
const need = <T>(v: T | undefined | null, what: string): T => { if (v === undefined || v === null) throw new UsageError(`missing "${what}"`); return v; };
function numbers(v: unknown, what: string, n?: number): number[] {
  if (!Array.isArray(v) || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) throw new UsageError(`"${what}" must be an array of finite numbers`);
  if (n !== undefined && v.length !== n) throw new UsageError(`"${what}" needs ${n} numbers, got ${v.length}`);
  return v as number[];
}
function number(v: unknown, what: string, dflt?: number): number {
  if (v === undefined && dflt !== undefined) return dflt;
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new UsageError(`"${what}" must be a finite number`);
  return v;
}
function matrix(v: unknown, what: string): Mat {
  if (!Array.isArray(v) || !v.length) throw new UsageError(`"${what}" must be a matrix (array of rows)`);
  return Mat.rows(v.map((r, i) => numbers(r, `${what}[${i}]`)));
}
function positive(v: unknown, what: string): number { const x = number(v, what); if (!(x > 0)) throw new UsageError(`"${what}" must be positive`); return x; }
const oneOf = <T extends string>(v: unknown, what: string, all: readonly T[]): T => { if (!all.includes(v as T)) throw new UsageError(`"${what}" must be one of ${all.join(', ')}`); return v as T; };

/** A robot by catalogue name, inline description, or URDF text. */
export function robot(s: Json): Model {
  if (typeof s.urdf === 'string') return compile(parseUrdf(s.urdf).spec);
  const r = need(s.robot, 'robot');
  if (typeof r === 'string') {
    if (!Object.hasOwn(CATALOG, r)) throw new UsageError(`unknown robot "${r}"; known: ${Object.keys(CATALOG).join(', ')}`);
    return compile(CATALOG[r]());
  }
  return compile(r as RobotSpec);
}
function pose(v: unknown, what: string): Pose {
  const o = record(need(v, what), what);
  return { p: numbers(o.xyz, `${what}.xyz`, 3) as V3, R: rpy(o.rpy ? numbers(o.rpy, `${what}.rpy`, 3) : [0, 0, 0]) };
}
function obstacles(v: unknown): Obstacle[] {
  if (v === undefined) return [];
  if (!Array.isArray(v)) throw new UsageError('"obstacles" must be an array');
  return v.map((x, i): Obstacle => {
    const w = `obstacles[${i}]`, o = record(x, w), t = oneOf(o.type, `${w}.type`, ['box', 'sphere', 'capsule', 'cylinder', 'hull'] as const), P = pose({ xyz: o.xyz ?? [0, 0, 0], rpy: o.rpy }, w);
    const shape: Convex = t === 'box' ? { kind: 'box', h: mul3(numbers(o.size, `${w}.size`, 3).map((x) => positive(x, `${w}.size`)), 0.5), r: 0 } : t === 'sphere' ? { kind: 'point', r: positive(o.radius, `${w}.radius`) }
      : t === 'capsule' ? { kind: 'segment', half: positive(o.length, `${w}.length`) / 2, r: positive(o.radius, `${w}.radius`) } : t === 'cylinder' ? { kind: 'cylinder', radius: positive(o.radius, `${w}.radius`), half: positive(o.length, `${w}.length`) / 2, r: 0 }
        : { kind: 'hull', r: 0, pts: list(o.points, `${w}.points`).map((p, k) => numbers(p, `${w}.points[${k}]`, 3) as V3) };
    return { shape, pose: P };
  });
}
const record = (v: unknown, what: string): Json => { if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new UsageError(`"${what}" must be an object`); return v as Json; };
const list = (v: unknown, what: string): unknown[] => { if (!Array.isArray(v)) throw new UsageError(`"${what}" must be an array`); return v; };
function within(v: unknown, what: string, lo: number, hi: number, dflt?: number): number { const x = number(v, what, dflt); if (x < lo || x > hi) throw new UsageError(`"${what}" must be between ${lo} and ${hi}`); return x; }
const rows = (m: Mat): number[][] => Array.from({ length: m.r }, (_, i) => [...m.row(i)]);

export function solveCmd(s: Json): Json {
  switch (oneOf(s.problem, 'problem', ['fk', 'ik', 'ik6r', 'jacobian', 'id', 'fd', 'mass', 'qp', 'lqr', 'curve'] as const)) {
    case 'fk': { const m = robot(s), T = framePose(m, numbers(s.q, 'q', m.nq), String(need(s.frame, 'frame'))); return { xyz: T.p, quat: quatFromR(T.R) }; }
    case 'jacobian': { const m = robot(s), q = numbers(s.q, 'q', m.nq), f = frameOf(m, String(need(s.frame, 'frame'))), w = manipulability(m, q, f); return { J: rows(frameJacobian(m, kinematics(m, q), f)), manipulability: w.w, condition: w.condition }; }
    case 'id': { const m = robot(s); return { tau: [...rnea(m, numbers(s.q, 'q', m.nq), numbers(s.v, 'v', m.nv), numbers(s.a, 'a', m.nv))] }; }
    case 'fd': { const m = robot(s); return { a: [...aba(m, numbers(s.q, 'q', m.nq), numbers(s.v, 'v', m.nv), numbers(s.tau, 'tau', m.nv))] }; }
    case 'mass': { const m = robot(s), q = numbers(s.q, 'q', m.nq); return { M: rows(crba(m, q)), gravity: [...gravityTorque(m, q)] }; }
    case 'ik6r': {
      const T = pose(s.target, 'target'), g = { ...defaultArm, ...((s.geometry as Partial<Arm6R>) ?? {}) }, lim = s.limits as Json | undefined;
      const sols = ik6r(g, T, lim ? { lower: numbers(lim.lower, 'limits.lower', 6), upper: numbers(lim.upper, 'limits.upper', 6) } : undefined);
      return { count: sols.length, solutions: sols };
    }
    case 'ik': {
      const m = robot(s), T = pose(s.target, 'target'), f = String(need(s.frame, 'frame')), o = { positionOnly: s.positionOnly === true };
      if (s.all === true) return { solutions: solveIKAll(m, f, T, { ...o, restarts: within(s.restarts, 'restarts', 1, 1e5, 60) }).map((q) => [...q]) };
      const r = solveIK(m, f, T, s.q ? numbers(s.q, 'q', m.nq) : neutral(m), o);
      return { ok: r.ok, q: [...r.q], error: r.error, iterations: r.iterations };
    }
    case 'qp': {
      const P = matrix(s.P, 'P'), q = numbers(s.q, 'q', P.r), pair = (M: string, v: string): [Mat, number[]] | null => { if (s[M] === undefined && s[v] === undefined) return null; const A = matrix(s[M], M); if (A.c !== P.r) throw new UsageError(`"${M}" needs ${P.r} columns`); return [A, numbers(s[v], v, A.r)]; };
      if (P.r !== P.c || P.minus(P.T).maxAbs() > 1e-9 * (1 + P.maxAbs())) throw new UsageError('"P" must be square and symmetric');
      if (eigSym(P).w[0] < -1e-9 * (1 + P.maxAbs())) throw new UsageError('"P" must be positive semidefinite');
      const E = pair('A', 'b'), I = pair('G', 'h'), r = solveQP({ P, q, A: E?.[0], b: E?.[1], G: I?.[0], h: I?.[1] });
      return { status: r.status, x: [...r.x], y: [...r.y], z: [...r.z], iterations: r.iterations };
    }
    case 'lqr': { const a = [matrix(s.A, 'A'), matrix(s.B, 'B'), matrix(s.Q, 'Q'), matrix(s.R, 'R')] as const, r = s.discrete === true ? lqrDiscrete(...a) : lqrContinuous(...a); return { K: rows(r.K), P: rows(r.P) }; }
    case 'curve': {
      const a = numbers(s.from, 'from', 3) as P2, b = numbers(s.to, 'to', 3) as P2, c = (oneOf(s.kind, 'kind', ['dubins', 'reeds-shepp'] as const) === 'dubins' ? dubins : reedsShepp)(a, b, positive(s.radius ?? 1, 'radius'));
      if (!Number.isFinite(c.length)) throw new Error('the poses are too far apart to join');
      if (s.step !== undefined && !(c.length / positive(s.step, 'step') <= 1e6)) throw new UsageError('"step" gives more than a million samples');
      return { length: c.length, segments: c.segments.map((x) => ({ turn: x.turn, length: x.len * c.radius })), samples: s.step ? sampleCurve(a, c, positive(s.step, 'step')) : undefined };
    }
  }
}

export function planCmd(s: Json): Json {
  switch (oneOf(s.problem, 'problem', ['arm', 'car', 'mapf', 'minsnap'] as const)) {
    case 'arm': {
      const m = robot(s), sc = new Scene(m, obstacles(s.obstacles), { self: s.self !== false }), a = numbers(s.start, 'start', m.nq), b = numbers(s.goal, 'goal', m.nq), margin = number(s.margin, 'margin', 0);
      const joints = m.bodies.filter((x) => x.nq === 1);
      joints.forEach((x, i) => {
        for (const [n, v] of [['start', a[i]], ['goal', b[i]]] as const) if (v < x.lower - 1e-9 || v > x.upper + 1e-9 || Math.abs(v) > 1e3) throw new UsageError(`"${n}[${i}]" is outside the limits of ${x.jointName}`);
      });
      const S: Space = { lo: joints.map((x, i) => Math.max(x.lower, Math.min(-Math.PI, a[i], b[i]))), hi: joints.map((x, i) => Math.min(x.upper, Math.max(Math.PI, a[i], b[i]))), free: (q) => sc.free(q, margin), edge: (p, q) => sc.edgeFree(p, q, margin) };
      const seed = number(s.seed, 'seed', 1), n = number(s.iterations, 'iterations', 1500), planner = oneOf(s.planner ?? 'rrt-connect', 'planner', ['rrt-connect', 'rrt-star', 'informed-rrt-star', 'prm-star', 'bit-star'] as const);
      const r: PlanResult = planner === 'rrt-connect' ? rrtConnect(S, a, b, { seed, iterations: n }) : planner === 'prm-star' ? prmStar(S, a, b, { seed, samples: n }) : planner === 'bit-star' ? bitStar(S, a, b, { seed, batches: Math.max(1, Math.round(n / 100)) }) : rrtStar(S, a, b, { seed, iterations: n, informed: planner !== 'rrt-star' });
      if (!r.path) return { ok: false, reason: !sc.free(a, margin) ? 'the start is in collision' : !sc.free(b, margin) ? 'the goal is in collision' : 'no path found within the iteration limit', nodes: r.nodes, iterations: r.iterations };
      const path = s.shortcut === false ? r.path : shortcut(S, r.path, 80, seed);
      const out: Json = { ok: true, planner, cost: r.cost, nodes: r.nodes, iterations: r.iterations, path, waypointClearance: Math.min(...path.map((q) => sc.clearance(q))) };
      if (s.time === true && path.length > 1) {
        const { spline: sp, certificate: c } = certifiedSpline(sc, path, 0), N = Math.max(200, 4 * path.length), grid = Array.from({ length: N + 1 }, (_, i) => (sp.length * i) / N), t = toppra(grid, grid.map((x) => kinematicRows(sp.at(x), joints.map((j) => Math.min(j.velocity, 1e3)), joints.map(() => number(s.acceleration, 'acceleration', 5)))));
        out.timing = { ok: t.ok, duration: t.time, certified: c.ok, checks: c.checks, minClearance: c.minClearance };
      }
      return out;
    }
    case 'car': {
      const w = positive(s.width, 'width'), h = positive(s.height, 'height'), boxes = list(s.boxes ?? [], 'boxes').map((b, i) => numbers(b, `boxes[${i}]`, 4)), L = number(s.length, 'length', 0.8), R = positive(s.radius ?? 1, 'radius');
      // the search grid has cells of a quarter of the turning radius
      if (!((w / R) * (h / R) <= 4e4)) throw new UsageError('the world is too large for this turning radius');
      const world: CarWorld = { width: w, height: h, free: ([x, y, t]) => [-0.2, 0.1, 0.5, 1].every((f) => { const px = x + f * L * Math.cos(t), py = y + f * L * Math.sin(t), c = 0.25 * L; return px > c && py > c && px < w - c && py < h - c && boxes.every((b) => px < b[0] - c || px > b[2] + c || py < b[1] - c || py > b[3] + c); }) };
      const r = hybridAStar(world, numbers(s.start, 'start', 3) as P2, numbers(s.goal, 'goal', 3) as P2, { radius: R });
      return r ? { ok: true, length: r.length, expanded: r.expanded, poses: r.poses, direction: r.direction } : { ok: false };
    }
    case 'mapf': {
      const map = need(s.map, 'map') as unknown;
      if (!Array.isArray(map) || !map.length || !map.every((r) => typeof r === 'string' && r.length === (map[0] as string).length)) throw new UsageError('"map" must be equal-length strings');
      const g = map as string[], cells = (v: unknown, n: string): Cell[] => list(need(v, n), n).map((c, i) => { const p = numbers(c, `${n}[${i}]`, 2) as Cell; if (g[p[1]]?.[p[0]] === undefined || g[p[1]][p[0]] === '#') throw new UsageError(`${n}[${i}] is not a free cell`); return p; });
      const a = cells(s.starts, 'starts'), b = cells(s.goals, 'goals');
      if (a.length !== b.length) throw new UsageError('starts and goals differ in number');
      for (const [n, c] of [['starts', a], ['goals', b]] as const) if (new Set(c.map(String)).size !== c.length) throw new UsageError(`two agents share a cell in ${n}`);
      const r = cbs({ w: g[0].length, h: g.length, blocked: (x, y) => g[y][x] === '#' }, a, b);
      return r ? { ok: true, ...r } : { ok: false };
    }
    case 'minsnap': { const p = list(need(s.points, 'points'), 'points').map((x, i) => numbers(x, `points[${i}]`)), t = s.times ? numbers(s.times, 'times') : allocateTimes(p, number(s.duration, 'duration')), r = minSnap(p, t); return { times: t, pieces: r, snap: snapOf(r) }; }
  }
}

export function simulateCmd(s: Json): Json {
  const h = number(s.dt, 'dt', 1e-3), T = number(s.duration, 'duration', 1), every = Math.max(1, Math.round(number(s.sample, 'sample', 0.05) / h)), N = Math.round(T / h);
  if (!(h > 0) || !(T > 0) || N > 5e6) throw new UsageError('dt and duration must be positive and at most five million steps');
  if (s.problem === 'walk') {
    const w = new Walker(compile(CATALOG.quadruped()), { speed: within(s.speed, 'speed', -1, 1, 0.06), gait: oneOf(s.gait ?? 'walk', 'gait', ['walk', 'trot', 'stand'] as const) } as Partial<WalkParams>), log: Json[] = [];
    let failed = 0;
    for (let i = 0; i < N; i++) { w.step(h); if (!w.last?.ok) failed++; if (i % every === 0) log.push({ t: w.t, trunk: w.trunk.p, up: w.trunk.R[8], swinging: [...w.swinging] }); }
    return { final: w.trunk.p, failedQPs: failed, samples: log };
  }
  const m = robot(s), q0 = s.q ? Float64Array.from(numbers(s.q, 'q', m.nq)) : neutral(m), v0 = s.v ? Float64Array.from(numbers(s.v, 'v', m.nv)) : new Float64Array(m.nv), tau = s.tau ? numbers(s.tau, 'tau', m.nv) : new Array<number>(m.nv).fill(0);
  let x: State = { q: m.loops.length ? closeLoops(m, q0).q : q0, v: v0 };
  const contacts = (list(s.contacts ?? [], 'contacts').map((c, i) => record(c, `contacts[${i}]`))).map((c, i): ContactPoint => ({ body: frameOf(m, String(need(c.link, `contacts[${i}].link`))).body, point: numbers(c.point ?? [0, 0, 0], `contacts[${i}].point`, 3) as V3, radius: number(c.radius, 'radius', 0) })), planes: Plane[] = contacts.length ? [{ n: [0, 0, 1], d: number(s.ground, 'ground', 0), mu: number(s.mu, 'mu', 0.6) }] : [];
  const kind = oneOf(s.integrator ?? (contacts.length || m.loops.length ? 'contact' : 'rk4'), 'integrator', ['rk4', 'symplectic', 'energy', 'contact', 'held'] as const), E0 = energy(m, x.q, x.v), out: Json[] = [];
  for (let i = 0; i <= N; i++) {
    if (i % every === 0) out.push({ t: i * h, q: [...x.q], v: [...x.v], energy: energy(m, x.q, x.v), loop: m.loops.length ? Math.hypot(...loopError(m, x.q)) : undefined });
    if (kind === 'rk4') x = stepRK4(m, x, h, () => tau);
    else if (kind === 'symplectic') x = stepSymplectic(m, x, h, () => tau);
    else if (kind === 'energy') x = stepEnergyConserving(m, x, h);
    else if (kind === 'contact') x = stepContact(m, x, h, tau, contacts, planes).state;
    else { const a = heldDynamics(m, x, tau, contacts, 20).qdd, v = x.v.map((y, k) => y + h * a[k]); x = { q: integrate(m, x.q, v, h), v }; }
    if (!x.q.every(Number.isFinite)) throw new Error(`simulation diverged at t = ${i * h}`);
  }
  return { integrator: kind, steps: N, energyStart: E0, energyEnd: energy(m, x.q, x.v), samples: out };
}

export function estimateCmd(s: Json): Json {
  switch (oneOf(s.problem, 'problem', ['posegraph', 'slam', 'handeye'] as const)) {
    case 'posegraph': {
      const g = new Graph(), P = list(need(s.poses, 'poses'), 'poses').map((p, i) => numbers(p, `poses[${i}]`, 3) as P2);
      P.forEach((p) => g.addVariable(se2, p));
      g.add(prior(0, se2, P[0], Mat.eye(3, 1e3)));
      list(need(s.edges, 'edges'), 'edges').forEach((x, i) => {
        const e = record(x, `edges[${i}]`);
        const [a, b] = numbers(e.between, `edges[${i}].between`, 2), z = numbers(e.z, `edges[${i}].z`, 3) as P2, sd = e.sd ? numbers(e.sd, `edges[${i}].sd`, 3) : [0.1, 0.1, 0.05];
        if (!P[a] || !P[b] || a === b) throw new UsageError(`edges[${i}] refers to unknown poses`);
        g.add(between(a, b, z, sqrtInfo(Mat.diag(sd.map((x) => x * x))), e.robust === undefined ? undefined : number(e.robust, 'robust')));
      });
      const r = g.optimize({ method: s.method === 'gn' ? 'gn' : 'lm' });
      return { ...r, poses: g.values };
    }
    case 'slam': {
      const rng = new Rng(number(s.seed, 'seed', 5)), walls = floorPlan(), path = driveLoop(within(s.laps, 'laps', 1, 20, 1)), odo = odometry(path, rng), cov = Mat.diag([4e-4, 1e-4, 7e-5]), sl = new Slam2D({ matchOdometry: s.matchOdometry === true, closeLoops: s.closeLoops !== false });
      path.forEach((p, i) => sl.add(i ? odo[i - 1] : [0, 0, 0], scan(walls, p, { noise: number(s.noise, 'noise', 0.015), rng }), p, cov));
      return { frames: path.length, loops: sl.loops, rmse: sl.error(), odometryRmse: sl.odomError(), poses: sl.poses };
    }
    case 'handeye': { const f = (v: unknown, n: string): Pose[] => list(need(v, n), n).map((x, i) => pose(x, `${n}[${i}]`)), A = f(s.A, 'A'), B = f(s.B, 'B'); if (A.length !== B.length || A.length < 2) throw new UsageError('A and B need the same number of motions, at least two'); const X = handEye(A, B); return { xyz: X.p, quat: quatFromR(X.R) }; }
  }
}
