/** Stable sparse RRT: forward propagation of a control system, keeping one cheap node per witness neighbourhood. */
import { Rng } from '../math/rng.ts';

export interface ControlSystem {
  step(x: number[], u: number[], dt: number): number[];
  uLo: number[];
  uHi: number[];
  lo: number[];
  hi: number[];
  valid(x: number[]): boolean;
  distance(a: number[], b: number[]): number;
}
export interface KinoResult { states: number[][]; controls: { u: number[]; T: number }[]; cost: number; nodes: number }
interface KNode { x: number[]; par: KNode | null; u: number[]; T: number; cost: number; active: boolean; kids: number }

export function sst(sys: ControlSystem, start: number[], goal: (x: number[]) => boolean, goalSample: number[], o: { seed?: number; iterations?: number; dt?: number; maxSteps?: number; dBest?: number; dWitness?: number; goalBias?: number } = {}): KinoResult | null {
  const rng = new Rng(o.seed ?? 1), dt = o.dt ?? 0.05, K = o.maxSteps ?? 10, dB = o.dBest ?? 0.3, dW = o.dWitness ?? 0.15;
  let nodes: KNode[] = [{ x: start, par: null, u: [], T: 0, cost: 0, active: true, kids: 0 }];
  const wit: { x: number[]; rep: KNode | null }[] = [{ x: start, rep: nodes[0] }];
  let best: KNode | null = null;
  for (let it = 0; it < (o.iterations ?? 20000); it++) {
    const s = rng.next() < (o.goalBias ?? 0.1) ? goalSample : sys.lo.map((l, i) => rng.range(l, sys.hi[i]));
    let sel: KNode | null = null, bc = Infinity, nd = Infinity, nn: KNode | null = null;
    for (const n of nodes) if (n.active) {
      const d = sys.distance(n.x, s);
      if (d < dB && n.cost < bc) { bc = n.cost; sel = n; }
      if (d < nd) { nd = d; nn = n; }
    }
    sel ??= nn;
    if (!sel) return null;
    const u = sys.uLo.map((l, i) => rng.range(l, sys.uHi[i])), steps = 1 + rng.int(K);
    let x = sel.x, ok = true;
    for (let k = 0; k < steps && ok; k++) { x = sys.step(x, u, dt); ok = sys.valid(x); }
    const cost = sel.cost + steps * dt;
    if (!ok || (best && cost >= best.cost)) continue;
    let w = wit[0], wd = Infinity;
    for (const c of wit) { const d = sys.distance(c.x, x); if (d < wd) { wd = d; w = c; } }
    if (wd > dW) { w = { x, rep: null }; wit.push(w); }
    if (w.rep && w.rep.cost <= cost) continue;
    const n: KNode = { x, par: sel, u, T: steps * dt, cost, active: true, kids: 0 };
    sel.kids++;
    nodes.push(n);
    const old = w.rep;
    w.rep = n;
    if (old) {
      old.active = false;
      let k: KNode | null = old;
      const dead = new Set<KNode>();
      while (k && !k.active && k.kids === 0 && k !== best && k.par) { dead.add(k); k.par.kids--; k = k.par; }
      if (dead.size) nodes = nodes.filter((z) => !dead.has(z));
    }
    if (goal(x) && (!best || cost < best.cost)) best = n;
  }
  if (!best) return null;
  const chain: KNode[] = [];
  for (let k: KNode | null = best; k; k = k.par) chain.push(k);
  chain.reverse();
  return { states: chain.map((c) => c.x), controls: chain.slice(1).map((c) => ({ u: c.u, T: c.T })), cost: best.cost, nodes: nodes.length };
}
