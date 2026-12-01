/** Car-like search: hybrid A* with Reeds-Shepp expansion, and an exact state lattice of Dubins primitives. */
import { type P2, wrap } from '../math/lie.ts';
import { advance, dubins, reedsShepp, sampleCurve, type Curve, type Turn } from './curves.ts';
import { drain, Heap, type Steps } from './sampling.ts';

export interface CarWorld {
  width: number;
  height: number;
  /** True when the car can occupy this pose. */
  free(p: P2): boolean;
}
export interface CarPath { poses: P2[]; length: number; expanded: number; direction: number[] }

const curveFree = (w: CarWorld, a: P2, c: Curve, step: number): boolean => sampleCurve(a, c, step).every((p) => w.free(p));

/** 2-D shortest grid distance to the goal, ignoring heading. A guide, not an admissible bound: eight-connected steps overestimate diagonals slightly. */
export function gridHeuristic(w: CarWorld, goal: P2, cell: number): (x: number, y: number) => number {
  const nx = Math.ceil(w.width / cell), ny = Math.ceil(w.height / cell), d = new Float64Array(nx * ny).fill(Infinity), H = new Heap<number>();
  // a cell is passable when some sampled heading fits somewhere in it
  const open = new Uint8Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) for (let k = 0; k < 8 && !open[j * nx + i]; k++) for (const [u, v] of [[0.5, 0.5], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]]) if (w.free([(i + u) * cell, (j + v) * cell, (k * Math.PI) / 4])) { open[j * nx + i] = 1; break; }
  const at = (x: number, y: number): number => Math.min(ny - 1, Math.max(0, Math.floor(y / cell))) * nx + Math.min(nx - 1, Math.max(0, Math.floor(x / cell)));
  const s = at(goal[0], goal[1]);
  d[s] = 0; H.push(0, s);
  while (H.size) {
    const k = H.top(), c = H.pop() as number;
    if (k > d[c]) continue;
    const x = c % nx, y = (c - x) / nx;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      if ((!dx && !dy) || x + dx < 0 || y + dy < 0 || x + dx >= nx || y + dy >= ny) continue;
      const n = (y + dy) * nx + x + dx, g = k + cell * Math.hypot(dx, dy);
      if (open[n] && g < d[n] - 1e-12) { d[n] = g; H.push(g, n); }
    }
  }
  return (x, y) => d[at(x, y)] - 2 * cell;
}

/** Hybrid A*: continuous states, discretised for duplicate detection, finished by an exact Reeds-Shepp curve. */
export interface HybridOptions { radius: number; cell?: number; headings?: number; step?: number; reversePenalty?: number; maxExpand?: number; check?: number }
export const hybridAStar = (w: CarWorld, start: P2, goal: P2, o: HybridOptions = { radius: 1 }): CarPath | null => drain(hybridAStarTask(w, start, goal, o));
export function* hybridAStarTask(w: CarWorld, start: P2, goal: P2, o: HybridOptions = { radius: 1 }): Steps<CarPath | null> {
  const R = o.radius, cell = o.cell ?? R / 4, NH = o.headings ?? 72, step = o.step ?? cell * 1.5, rp = o.reversePenalty ?? 1.3, chk = o.check ?? cell / 4;
  if (!w.free(start) || !w.free(goal)) return null;
  const grid = gridHeuristic(w, goal, cell), h = (p: P2): number => Math.max(reedsShepp(p, goal, R).length, grid(p[0], p[1]));
  interface N { p: P2; g: number; par: N | null; poses: P2[]; dir: number }
  const columns = Math.ceil(w.width / cell) + 1;
  const key = (p: P2): number => (Math.floor(p[1] / cell) * columns + Math.floor(p[0] / cell)) * NH + (Math.round((wrap(p[2]) / (2 * Math.PI)) * NH + NH) % NH);
  const best = new Map<number, number>(), H = new Heap<N>();
  H.push(h(start), { p: start, g: 0, par: null, poses: [start], dir: 1 });
  best.set(key(start), 0);
  let expanded = 0;
  const finish = (n: N, c: Curve): CarPath => {
    const chain: N[] = [];
    for (let k: N | null = n; k; k = k.par) chain.push(k);
    const poses: P2[] = [], direction: number[] = [];
    let length = c.length;
    for (const k of chain.reverse()) { k.poses.forEach((p, i) => { if (i || !k.par) { poses.push(p); direction.push(k.dir); } }); if (k.par) length += step; }
    let p = n.p;
    for (const s of c.segments) { sampleCurve(p, { segments: [s], length: Math.abs(s.len) * R, radius: R }, chk).slice(1).forEach((x) => { poses.push(x); direction.push(Math.sign(s.len)); }); p = advance(p, s, R); }
    return { poses, length, expanded, direction };
  };
  while (H.size && expanded < (o.maxExpand ?? 60000)) {
    yield;
    const n = H.pop() as N;
    if (n.g > (best.get(key(n.p)) ?? Infinity) + 1e-9) continue;
    expanded++;
    const direct = reedsShepp(n.p, goal, R);
    if ((direct.length < 6 * R || expanded % 8 === 1) && curveFree(w, n.p, direct, chk)) return finish(n, direct);
    for (const turn of ['L', 'S', 'R'] as Turn[]) for (const dir of [1, -1]) {
      const c: Curve = { segments: [{ turn, len: (dir * step) / R }], length: step, radius: R }, poses = sampleCurve(n.p, c, chk);
      if (!poses.every((p) => w.free(p))) continue;
      const p = poses[poses.length - 1], g = n.g + step * (dir < 0 ? rp : 1) + (dir !== n.dir && n.par ? 0.2 * R : 0), k = key(p);
      if (g < (best.get(k) ?? Infinity) - 1e-9) { best.set(k, g); H.push(g + h(p), { p, g, par: n, poses, dir }); }
    }
  }
  return null;
}

export interface Lattice { cell: number; radius: number; prims: { dx: number; dy: number; th: number; c: Curve }[][] }
/** Eight-heading lattice whose edges are exact Dubins curves between lattice states within `reach` cells. */
export function buildLattice(cell: number, radius: number, reach = 3): Lattice {
  const prims: Lattice['prims'] = [];
  for (let t = 0; t < 8; t++) {
    const a: P2 = [0, 0, (t * Math.PI) / 4], list: Lattice['prims'][number] = [];
    for (let dx = -reach; dx <= reach; dx++) for (let dy = -reach; dy <= reach; dy++) for (let u = -2; u <= 2; u++) {
      if (!dx && !dy) continue;
      const th = (t + u + 8) % 8, c = dubins(a, [dx * cell, dy * cell, (th * Math.PI) / 4], radius);
      if (c.length < 1.25 * cell * Math.hypot(dx, dy) + 1e-9) list.push({ dx, dy, th, c });
    }
    prims.push(list);
  }
  return { cell, radius, prims };
}
/** A* on the lattice. `heuristic: false` turns it into Dijkstra, which the tests use as the optimality reference. */
export function latticeAStar(w: CarWorld, L: Lattice, start: [number, number, number], goal: [number, number, number], heuristic = true, check = 0.05): CarPath | null {
  const nx = Math.round(w.width / L.cell), ny = Math.round(w.height / L.cell), id = (x: number, y: number, t: number): number => (y * (nx + 1) + x) * 8 + t;
  const pose = (x: number, y: number, t: number): P2 => [x * L.cell, y * L.cell, (t * Math.PI) / 4];
  const g = new Map<number, number>(), par = new Map<number, { from: [number, number, number]; c: Curve }>(), done = new Set<number>(), H = new Heap<[number, number, number]>(), gp = pose(...goal);
  const h = (x: number, y: number, t: number): number => (heuristic ? dubins(pose(x, y, t), gp, L.radius).length : 0);
  g.set(id(...start), 0); H.push(h(...start), start);
  let expanded = 0;
  while (H.size) {
    const s = H.pop() as [number, number, number], k = id(...s);
    if (done.has(k)) continue;
    done.add(k); expanded++;
    if (s[0] === goal[0] && s[1] === goal[1] && s[2] === goal[2]) {
      const legs: { from: [number, number, number]; c: Curve }[] = [];
      for (let c = k; par.has(c);) { const e = par.get(c) as { from: [number, number, number]; c: Curve }; legs.push(e); c = id(...e.from); }
      const poses: P2[] = [pose(...start)];
      for (const e of legs.reverse()) poses.push(...sampleCurve(pose(...e.from), e.c, check).slice(1));
      return { poses, length: g.get(k) as number, expanded, direction: poses.map(() => 1) };
    }
    for (const p of L.prims[s[2]]) {
      const x = s[0] + p.dx, y = s[1] + p.dy, n = id(x, y, p.th);
      if (x < 0 || y < 0 || x > nx || y > ny || done.has(n)) continue;
      const ng = (g.get(k) as number) + p.c.length;
      if (ng >= (g.get(n) ?? Infinity) - 1e-12 || !curveFree(w, pose(...s), p.c, check)) continue;
      g.set(n, ng); par.set(n, { from: s, c: p.c }); H.push(ng + h(x, y, p.th), [x, y, p.th]);
    }
  }
  return null;
}
