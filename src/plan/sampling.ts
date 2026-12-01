/** Sampling-based planners over an abstract configuration space. */
import { Rng } from '../math/rng.ts';

export interface Space {
  lo: number[];
  hi: number[];
  free(q: number[]): boolean;
  edge(a: number[], b: number[]): boolean;
}
export interface PlanResult { path: number[][] | null; cost: number; nodes: number; iterations: number; history: { iteration: number; cost: number }[] }

/** A search that can be run a slice at a time: every `yield` is a safe place to pause. */
export type Steps<T> = Generator<undefined, T, undefined>;
export function drain<T>(t: Steps<T>): T {
  for (;;) { const r = t.next(); if (r.done) return r.value; }
}

const dist = (a: number[], b: number[]): number => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s); };
export const pathLength = (p: number[][]): number => { let s = 0; for (let i = 1; i < p.length; i++) s += dist(p[i - 1], p[i]); return s; };
const sample = (S: Space, r: Rng): number[] => S.lo.map((l, i) => r.range(l, S.hi[i]));
const toward = (a: number[], b: number[], step: number): number[] => { const d = dist(a, b); return d <= step ? b.slice() : a.map((x, i) => x + (step * (b[i] - x)) / d); };
function nearest(nodes: number[][], q: number[]): number {
  let b = 0, bd = Infinity;
  for (let i = 0; i < nodes.length; i++) { const d = dist(nodes[i], q); if (d < bd) { bd = d; b = i; } }
  return b;
}
const none = (nodes: number, iterations: number): PlanResult => ({ path: null, cost: Infinity, nodes, iterations, history: [] });

/** RRT-Connect: two trees grown greedily towards each other. */
export interface RrtOptions { seed?: number; step?: number; iterations?: number }
export const rrtConnect = (S: Space, start: number[], goal: number[], o: RrtOptions = {}): PlanResult => drain(rrtConnectTask(S, start, goal, o));
export function* rrtConnectTask(S: Space, start: number[], goal: number[], o: RrtOptions = {}): Steps<PlanResult> {
  const rng = new Rng(o.seed ?? 1), step = o.step ?? 0.3, N = o.iterations ?? 5000;
  if (!S.free(start) || !S.free(goal)) return none(0, 0);
  if (S.edge(start, goal)) return { path: [start, goal], cost: dist(start, goal), nodes: 2, iterations: 0, history: [] };
  let A = { q: [start], p: [-1], isStart: true }, B = { q: [goal], p: [-1], isStart: false };
  for (let it = 1; it <= N; it++) {
    yield;
    const target = sample(S, rng), i = nearest(A.q, target), x = toward(A.q[i], target, step);
    if (S.free(x) && S.edge(A.q[i], x)) {
      A.q.push(x); A.p.push(i);
      let j = nearest(B.q, x);
      for (;;) {
        const y = toward(B.q[j], x, step);
        if (!S.free(y) || !S.edge(B.q[j], y)) break;
        B.q.push(y); B.p.push(j); j = B.q.length - 1;
        if (dist(y, x) < 1e-12) {
          const walk = (t: typeof A, k: number): number[][] => { const o2: number[][] = []; for (let c = k; c >= 0; c = t.p[c]) o2.push(t.q[c]); return o2; };
          const a = walk(A, A.q.length - 1), b = walk(B, j), [s, g] = A.isStart ? [a, b] : [b, a];
          const path = [...s.reverse(), ...g.slice(1)];
          return { path, cost: pathLength(path), nodes: A.q.length + B.q.length, iterations: it, history: [] };
        }
      }
    }
    [A, B] = [B, A];
  }
  return none(A.q.length + B.q.length, N);
}

/** Random short-cutting that only accepts certified edges. */
export const shortcut = (S: Space, path: number[][], rounds = 100, seed = 1): number[][] => drain(shortcutTask(S, path, rounds, seed));
export function* shortcutTask(S: Space, path: number[][], rounds = 100, seed = 1): Steps<number[][]> {
  const rng = new Rng(seed);
  let p = path.map((x) => x.slice());
  for (let k = 0; k < rounds && p.length > 2; k++) {
    yield;
    const lens = p.slice(1).map((x, i) => dist(p[i], x)), L = lens.reduce((a, b) => a + b, 0);
    const pick = (): { i: number; q: number[] } => { let u = rng.next() * L, i = 0; while (i < lens.length - 1 && u > lens[i]) u -= lens[i++]; const t = lens[i] ? Math.min(1, u / lens[i]) : 0; return { i, q: p[i].map((x, d) => x + t * (p[i + 1][d] - x)) }; };
    let a = pick(), b = pick();
    if (a.i > b.i) [a, b] = [b, a];
    if (a.i === b.i) continue;
    const cand = [...p.slice(0, a.i + 1), a.q, b.q, ...p.slice(b.i + 1)];
    if (pathLength(cand) < pathLength(p) - 1e-9 && S.edge(a.q, b.q) && S.edge(p[a.i], a.q) && S.edge(b.q, p[b.i + 1])) p = cand;
  }
  return p;
}

const unitBallVolume = (d: number): number => { let v = d % 2 ? 2 : 1; for (let k = d % 2 ? 3 : 2; k <= d; k += 2) v *= (2 * Math.PI) / k; return v; };
function gammaStar(S: Space): number {
  const d = S.lo.length, vol = S.lo.reduce((v, l, i) => v * (S.hi[i] - l), 1);
  return 2 * (1 + 1 / d) ** (1 / d) * (vol / unitBallVolume(d)) ** (1 / d) * 1.1;
}
/** Uniform sample of the prolate hyperspheroid with foci a, b and transverse diameter c. */
export function sampleInformed(rng: Rng, a: number[], b: number[], c: number): number[] {
  const d = a.length, cmin = dist(a, b), x = rng.gauss(d), n = Math.hypot(...x), r = rng.next() ** (1 / d);
  const r1 = c / 2, r2 = Math.sqrt(Math.max(0, c * c - cmin * cmin)) / 2;
  const y = x.map((v, i) => (v / n) * r * (i === 0 ? r1 : r2));
  // Householder reflection taking e1 to the focal axis
  const e = a.map((v, i) => (b[i] - v) / (cmin || 1)), w = e.map((v, i) => (i === 0 ? 1 - v : -v)), ww = w.reduce((s, v) => s + v * v, 0);
  const k = ww < 1e-18 ? 0 : (2 * w.reduce((s, v, i) => s + v * y[i], 0)) / ww;
  return y.map((v, i) => v - k * w[i] + (a[i] + b[i]) / 2);
}

/** RRT*, with optional informed sampling once a solution exists. */
export interface RrtStarOptions extends RrtOptions { informed?: boolean; goalBias?: number }
export const rrtStar = (S: Space, start: number[], goal: number[], o: RrtStarOptions = {}): PlanResult => drain(rrtStarTask(S, start, goal, o));
export function* rrtStarTask(S: Space, start: number[], goal: number[], o: RrtStarOptions = {}): Steps<PlanResult> {
  const rng = new Rng(o.seed ?? 1), step = o.step ?? 0.4, N = o.iterations ?? 3000, gamma = gammaStar(S), d = start.length;
  if (!S.free(start) || !S.free(goal)) return none(0, 0);
  if (dist(start, goal) < 1e-9) return { path: [start, goal], cost: dist(start, goal), nodes: 1, iterations: 0, history: [] };
  const q = [start], par = [-1], cost = [0], kids: number[][] = [[]], goals: number[] = [], history: PlanResult['history'] = [];
  let best = Infinity, samples = 0;
  const propagate = (i: number): void => { for (const k of kids[i]) { cost[k] = cost[i] + dist(q[i], q[k]); propagate(k); } };
  for (let it = 1; it <= N; it++) {
    yield;
    let x: number[];
    if (rng.next() < (o.goalBias ?? 0.05) && best === Infinity) x = goal.slice();
    else if (o.informed && best < Infinity) {
      // the ellipsoid may barely meet the box, or miss it when an end lies outside: give up after a while
      x = sampleInformed(rng, start, goal, best);
      for (let k = 0; k < 200 && x.some((v, i) => v < S.lo[i] || v > S.hi[i]); k++) x = sampleInformed(rng, start, goal, best);
      if (x.some((v, i) => v < S.lo[i] || v > S.hi[i])) x = sample(S, rng);
    } else x = sample(S, rng);
    const nn = nearest(q, x);
    x = toward(q[nn], x, step);
    if (dist(x, q[nn]) < 1e-9 || !S.free(x) || !S.edge(q[nn], x)) continue;
    samples++;
    const rad = Math.min(step * 2, gamma * (Math.log(samples + 1) / (samples + 1)) ** (1 / d)), near: number[] = [];
    for (let i = 0; i < q.length; i++) if (dist(q[i], x) <= rad) near.push(i);
    let p = nn, pc = cost[nn] + dist(q[nn], x);
    for (const i of near.sort((u, v) => cost[u] + dist(q[u], x) - cost[v] - dist(q[v], x))) {
      const c = cost[i] + dist(q[i], x);
      if (c >= pc) break;
      if (S.edge(q[i], x)) { p = i; pc = c; break; }
    }
    const id = q.length;
    q.push(x); par.push(p); cost.push(pc); kids.push([]); kids[p].push(id);
    for (const i of near) {
      const c = pc + dist(x, q[i]);
      if (i !== p && c < cost[i] - 1e-12 && S.edge(x, q[i])) { kids[par[i]].splice(kids[par[i]].indexOf(i), 1); par[i] = id; kids[id].push(i); cost[i] = c; propagate(i); }
    }
    if (dist(x, goal) < 1e-9) goals.push(id);
    else if (dist(x, goal) <= step && S.edge(x, goal)) {
      const g = q.length;
      q.push(goal.slice()); par.push(id); cost.push(pc + dist(x, goal)); kids.push([]); kids[id].push(g); goals.push(g);
    }
    let now = Infinity;
    for (const g of goals) now = Math.min(now, cost[g]);
    if (now < best - 1e-12) { best = now; history.push({ iteration: it, cost: best }); }
  }
  if (best === Infinity) return none(q.length, N);
  const g = goals.reduce((a, b) => (cost[b] < cost[a] ? b : a)), path: number[][] = [];
  for (let c = g; c >= 0; c = par[c]) path.push(q[c]);
  return { path: path.reverse(), cost: best, nodes: q.length, iterations: N, history };
}

class Heap<T> {
  private a: { k: number; v: T }[] = [];
  get size(): number { return this.a.length; }
  top(): number { return this.a.length ? this.a[0].k : Infinity; }
  push(k: number, v: T): void {
    const a = this.a;
    a.push({ k, v });
    for (let i = a.length - 1; i > 0;) { const p = (i - 1) >> 1; if (a[p].k <= a[i].k) break; [a[p], a[i]] = [a[i], a[p]]; i = p; }
  }
  pop(): T | undefined {
    const a = this.a;
    if (!a.length) return undefined;
    const r = a[0].v, last = a.pop() as { k: number; v: T };
    if (a.length) {
      a[0] = last;
      for (let i = 0;;) {
        let s = i;
        const l = 2 * i + 1;
        if (l < a.length && a[l].k < a[s].k) s = l;
        if (l + 1 < a.length && a[l + 1].k < a[s].k) s = l + 1;
        if (s === i) break;
        [a[s], a[i]] = [a[i], a[s]]; i = s;
      }
    }
    return r;
  }
}
export { Heap };

/** PRM*: a roadmap with the asymptotically optimal connection radius, searched by lazy A*. */
export function prmStar(S: Space, start: number[], goal: number[], o: { seed?: number; samples?: number } = {}): PlanResult {
  const rng = new Rng(o.seed ?? 1), N = o.samples ?? 600, q = [start, goal], d = start.length;
  if (!S.free(start) || !S.free(goal)) return none(0, 0);
  let tries = 0;
  while (q.length < N + 2 && tries++ < 50 * N) { const x = sample(S, rng); if (S.free(x)) q.push(x); }
  const rad = gammaStar(S) * (Math.log(q.length) / q.length) ** (1 / d), known = new Map<number, boolean>(), n = q.length;
  const adj: number[][] = q.map((a, i) => q.flatMap((b, j) => (i !== j && dist(a, b) <= rad ? [j] : [])));
  const ok = (i: number, j: number): boolean => {
    const k = Math.min(i, j) * n + Math.max(i, j);
    let v = known.get(k);
    if (v === undefined) known.set(k, (v = S.edge(q[i], q[j])));
    return v;
  };
  const g = new Float64Array(n).fill(Infinity), par = new Int32Array(n).fill(-1), done = new Uint8Array(n), H = new Heap<{ i: number; from: number; g: number }>();
  H.push(dist(start, goal), { i: 0, from: -1, g: 0 });
  for (let e = H.pop(); e; e = H.pop()) {
    if (done[e.i] || (e.from >= 0 && !ok(e.from, e.i))) continue;
    done[e.i] = 1; g[e.i] = e.g; par[e.i] = e.from;
    if (e.i === 1) break;
    for (const j of adj[e.i]) if (!done[j]) { const c = e.g + dist(q[e.i], q[j]); H.push(c + dist(q[j], goal), { i: j, from: e.i, g: c }); }
  }
  if (!done[1]) return none(n, tries);
  const path: number[][] = [];
  for (let c = 1; c >= 0; c = par[c]) path.push(q[c]);
  return { path: path.reverse(), cost: g[1], nodes: n, iterations: tries, history: [] };
}

/** BIT*: batches of informed samples, edges processed in order of optimistic solution cost. */
export interface BitOptions { seed?: number; batch?: number; batches?: number }
export const bitStar = (S: Space, start: number[], goal: number[], o: BitOptions = {}): PlanResult => drain(bitStarTask(S, start, goal, o));
export function* bitStarTask(S: Space, start: number[], goal: number[], o: BitOptions = {}): Steps<PlanResult> {
  const rng = new Rng(o.seed ?? 1), m = o.batch ?? 100, B = o.batches ?? 8, d = start.length, gamma = gammaStar(S);
  if (!S.free(start) || !S.free(goal)) return none(0, 0);
  interface V { q: number[]; g: number; par: V | null; kids: Set<V>; inTree: boolean }
  const mk = (q: number[], g: number, inTree: boolean): V => ({ q, g, par: null, kids: new Set(), inTree });
  const s = mk(start, 0, true), t = mk(goal, Infinity, false), history: PlanResult['history'] = [];
  let verts: V[] = [s, t], edges = 0;
  const h = (v: V): number => dist(v.q, goal), gh = (v: V): number => dist(v.q, start);
  const rejected = new WeakMap<V, WeakSet<V>>();
  const reprice = (v: V): void => { for (const k of v.kids) { k.g = v.g + dist(v.q, k.q); reprice(k); } };
  for (let b = 0; b < B; b++) {
    // prune samples that cannot improve the solution, then add a batch
    const dead = verts.filter((v) => v !== s && v !== t && gh(v) + h(v) >= t.g);
    for (const v of dead) { v.inTree = false; v.par?.kids.delete(v); for (const k of v.kids) { const drop = (x: V): void => { x.inTree = false; x.g = Infinity; x.par = null; for (const y of x.kids) drop(y); x.kids.clear(); }; drop(k); } v.kids.clear(); }
    verts = verts.filter((v) => !dead.includes(v));
    let added = 0, tries = 0;
    while (added < m && tries++ < 100 * m) {
      yield;
      const x = t.g < Infinity ? sampleInformed(rng, start, goal, t.g) : sample(S, rng);
      if (x.every((v, i) => v >= S.lo[i] && v <= S.hi[i]) && S.free(x)) { verts.push(mk(x, Infinity, false)); added++; }
    }
    const rad = gamma * (Math.log(verts.length) / verts.length) ** (1 / d), Q = new Heap<[V, V]>();
    const expand = (v: V): void => {
      for (const w of verts) if (w !== v && w !== s && w.par !== v) {
        const c = dist(v.q, w.q);
        if (c <= rad && gh(v) + c + h(w) < t.g && v.g + c < w.g) Q.push(v.g + c + h(w), [v, w]);
      }
    };
    for (const v of verts) if (v.inTree) expand(v);
    while (Q.size && Q.top() < t.g - 1e-12) {
      yield;
      const [v, w] = Q.pop() as [V, V];
      if (!v.inTree) continue;
      const c = dist(v.q, w.q);
      if (v.g + c >= w.g - 1e-12 || v.g + c + h(w) >= t.g) continue;
      if (rejected.get(v)?.has(w)) continue;
      edges++;
      if (!S.edge(v.q, w.q)) { if (!rejected.has(v)) rejected.set(v, new WeakSet()); rejected.get(v)?.add(w); continue; }
      w.par?.kids.delete(w);
      w.par = v; v.kids.add(w); w.g = v.g + c;
      const fresh = !w.inTree;
      w.inTree = true;
      reprice(w);
      if (w === t || t.inTree) { const last = history[history.length - 1]; if (!last || t.g < last.cost - 1e-12) history.push({ iteration: edges, cost: t.g }); }
      if (w !== t) { if (fresh) expand(w); else { const again = (x: V): void => { expand(x); x.kids.forEach(again); }; again(w); } }
    }
  }
  if (!t.inTree) return none(verts.length, edges);
  const path: number[][] = [];
  for (let c: V | null = t; c; c = c.par) path.push(c.q);
  return { path: path.reverse(), cost: t.g, nodes: verts.length, iterations: edges, history };
}
