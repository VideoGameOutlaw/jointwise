/** Multi-agent path finding on grids: conflict-based search, optimal in the sum of costs. */
import { Heap } from './sampling.ts';

export interface Grid { w: number; h: number; blocked: (x: number, y: number) => boolean }
export type Cell = [number, number];
interface Constraint { agent: number; cell: number; from: number; t: number } // from = -1 for a vertex constraint
export interface CbsResult { paths: Cell[][]; cost: number; expanded: number }

export function cbs(g: Grid, starts: Cell[], goals: Cell[], o: { maxExpand?: number } = {}): CbsResult | null {
  const id = (c: Cell): number => c[1] * g.w + c[0], k = starts.length;
  const nbr = (c: number): number[] => {
    const x = c % g.w, y = (c - x) / g.w, out = [c];
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const a = x + dx, b = y + dy; if (a >= 0 && b >= 0 && a < g.w && b < g.h && !g.blocked(a, b)) out.push(b * g.w + a); }
    return out;
  };
  const dists = goals.map((c) => {
    const d = new Map([[id(c), 0]]), q = [id(c)];
    for (let i = 0; i < q.length; i++) for (const n of nbr(q[i])) if (!d.has(n)) { d.set(n, (d.get(q[i]) as number) + 1); q.push(n); }
    return d;
  });
  if (starts.some((s, i) => !dists[i].has(id(s)))) return null;
  const low = (a: number, cons: Constraint[]): number[] | null => {
    const mine = cons.filter((c) => c.agent === a), V = new Set<string>(), E = new Set<string>();
    let tmax = 0, hold = 0;
    for (const c of mine) { tmax = Math.max(tmax, c.t); if (c.from < 0) { V.add(`${c.cell},${c.t}`); if (c.cell === id(goals[a])) hold = Math.max(hold, c.t + 1); } else E.add(`${c.from},${c.cell},${c.t}`); }
    const s = id(starts[a]), goal = id(goals[a]), horizon = g.w * g.h * 2 + tmax + 2;
    if (V.has(`${s},0`)) return null;
    interface N { c: number; t: number; par: N | null }
    const H = new Heap<N>(), seen = new Set<number>();
    H.push(dists[a].get(s) as number, { c: s, t: 0, par: null });
    for (let n = H.pop(); n; n = H.pop()) {
      const key = n.t * g.w * g.h + n.c;
      if (seen.has(key)) continue;
      seen.add(key);
      if (n.c === goal && n.t >= hold) { const p: number[] = []; for (let x: N | null = n; x; x = x.par) p.push(x.c); return p.reverse(); }
      if (n.t >= horizon) continue;
      for (const m of nbr(n.c)) if (!V.has(`${m},${n.t + 1}`) && !E.has(`${n.c},${m},${n.t + 1}`)) H.push(n.t + 1 + (dists[a].get(m) ?? Infinity) + 1e-6 * (dists[a].get(m) ?? 0), { c: m, t: n.t + 1, par: n });
    }
    return null;
  };
  const conflict = (p: number[][]): [Constraint, Constraint] | null => {
    const T = Math.max(...p.map((x) => x.length)), at = (i: number, t: number): number => p[i][Math.min(t, p[i].length - 1)];
    for (let t = 0; t < T; t++) for (let i = 0; i < k; i++) for (let j = 0; j < i; j++) {
      if (at(i, t) === at(j, t)) return [{ agent: i, cell: at(i, t), from: -1, t }, { agent: j, cell: at(j, t), from: -1, t }];
      if (t && at(i, t) === at(j, t - 1) && at(j, t) === at(i, t - 1)) return [{ agent: i, cell: at(i, t), from: at(i, t - 1), t }, { agent: j, cell: at(j, t), from: at(j, t - 1), t }];
    }
    return null;
  };
  interface Node { cons: Constraint[]; paths: number[][]; cost: number }
  const cost = (p: number[][]): number => p.reduce((s, x) => s + x.length - 1, 0), H = new Heap<Node>(), root: number[][] = [];
  for (let a = 0; a < k; a++) { const p = low(a, []); if (!p) return null; root.push(p); }
  H.push(cost(root), { cons: [], paths: root, cost: cost(root) });
  let expanded = 0;
  for (let n = H.pop(); n && expanded < (o.maxExpand ?? 20000); n = H.pop()) {
    expanded++;
    const c = conflict(n.paths);
    if (!c) return { paths: n.paths.map((p) => p.map((x): Cell => [x % g.w, Math.floor(x / g.w)])), cost: n.cost, expanded };
    for (const con of c) {
      const cons = [...n.cons, con], p = low(con.agent, cons);
      if (!p) continue;
      const paths = n.paths.slice();
      paths[con.agent] = p;
      H.push(cost(paths) + 1e-7 * expanded, { cons, paths, cost: cost(paths) });
    }
  }
  return null;
}

/** Exhaustive A* in the joint space; the optimality reference for small cases. */
export function jointAStar(g: Grid, starts: Cell[], goals: Cell[]): number | null {
  const id = (c: Cell): number => c[1] * g.w + c[0], k = starts.length, G = goals.map(id), n = g.w * g.h;
  const moves = (c: number): number[] => { const x = c % g.w, y = (c - x) / g.w, o = [c]; for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const a = x + dx, b = y + dy; if (a >= 0 && b >= 0 && a < g.w && b < g.h && !g.blocked(a, b)) o.push(b * g.w + a); } return o; };
  // state: positions plus a bit per agent saying it has stopped for good
  const key = (s: number[], stop: number): string => `${s.join(',')}|${stop}`;
  const dist = new Map<string, number>(), H = new Heap<{ s: number[]; stop: number; c: number }>(), s0 = starts.map(id);
  const h = (s: number[], stop: number): number => s.reduce((z, c, i) => z + (stop & (1 << i) ? 0 : Math.abs((c % g.w) - (G[i] % g.w)) + Math.abs(Math.floor(c / g.w) - Math.floor(G[i] / g.w))), 0);
  const put = (s: number[], stop: number, c: number): void => {
    // stopping at the goal is free and permanent
    for (let sub = 0; sub < 1 << k; sub++) {
      if (sub & stop) continue;
      let ok = true;
      for (let i = 0; i < k; i++) if (sub & (1 << i) && s[i] !== G[i]) ok = false;
      if (!ok) continue;
      const st = stop | sub, kk = key(s, st);
      if (c < (dist.get(kk) ?? Infinity)) { dist.set(kk, c); H.push(c + h(s, st), { s, stop: st, c }); }
    }
  };
  put(s0, 0, 0);
  for (let e = H.pop(); e; e = H.pop()) {
    if (e.c > (dist.get(key(e.s, e.stop)) as number)) continue;
    if (e.stop === (1 << k) - 1) return e.c;
    const cur = e, next: number[] = [];
    const rec = (i: number): void => {
      if (i === k) { put(next.slice(), cur.stop, cur.c + k - popcount(cur.stop)); return; }
      for (const m of cur.stop & (1 << i) ? [cur.s[i]] : moves(cur.s[i])) {
        let ok = true;
        for (let j = 0; j < i && ok; j++) if (next[j] === m || (next[j] === cur.s[i] && m === cur.s[j])) ok = false;
        if (!ok) continue;
        next[i] = m; rec(i + 1); next.length = i;
      }
    };
    rec(0);
    if (dist.size > n * 200000) return null;
  }
  return null;
}
function popcount(x: number): number { let c = 0; for (; x; x &= x - 1) c++; return c; }
