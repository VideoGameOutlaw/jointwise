/** Plate 6: a car that can reverse. Drag the bay; exact Reeds-Shepp curves and hybrid A* do the rest. */
import { type P2 } from './math.ts';
import { reedsShepp, sampleCurve, type Curve } from '../../src/plan/curves.ts';
import { hybridAStarTask, type CarPath, type CarWorld } from '../../src/plan/lattice.ts';
import { FAINT, INK, RED, TINT, WASH, type Pen } from './pen.ts';
import { drain, type Steps } from '../../src/plan/sampling.ts';
import { f2, slice, type Control, type Plate } from './plate.ts';

const W = 12, H = 8, R = 1;
export class ParkPlate implements Plate {
  id = 'park';
  title = 'Park';
  steps = ['Drag the dashed bay, or the car, to a new place.', 'The thin curve is the shortest one with nothing in the way.', 'The red curve is the one that fits between the walls.'];
  start: P2 = [1.6, 1.4, 0];
  goal: P2 = [10.4, 5.2, -Math.PI / 2];
  walls: [number, number, number, number][] = [[4.6, 0, 5.4, 4.8], [7.6, 3, 8.4, 8]];
  path: CarPath | null = null;
  free: Curve | null = null;
  ms = 0;
  t = 0;
  dragging: 'start' | 'goal' | null = null;
  selected: 'start' | 'goal' = 'goal';
  still = false;
  private dirty = true;
  private job: Steps<void> | null = null;
  private map = { s: 1, x: 0, y: 0 };
  readonly controls: Control[];
  constructor() {
    const ang = (k: 'start' | 'goal'): { get(): number; set(v: number): void } => ({ get: () => this[k][2], set: (v) => { this[k][2] = v; this.dirty = true; } });
    this.controls = [
      { kind: 'range', id: 'ga', label: 'Bay heading', min: -3.14, max: 3.14, step: 0.05, ...ang('goal'), unit: 'rad' },
      { kind: 'range', id: 'sa', label: 'Car heading', min: -3.14, max: 3.14, step: 0.05, ...ang('start'), unit: 'rad' },
      { kind: 'select', id: 'walls', label: 'Walls', options: [['two', 'Two'], ['one', 'One'], ['none', 'None']], get: () => ['none', 'one', 'two'][this.walls.length], set: (v) => { this.walls = ([[4.6, 0, 5.4, 4.8], [7.6, 3, 8.4, 8]] as [number, number, number, number][]).slice(0, { none: 0, one: 1, two: 2 }[v]); this.dirty = true; } },
      { kind: 'button', id: 'swap', label: 'Swap ends', press: () => { [this.start, this.goal] = [this.goal, this.start]; this.dirty = true; } },
    ];
  }
  world(): CarWorld { return { width: W, height: H, free: ([x, y, t]) => [-0.15, 0.3, 0.75].every((f) => { const px = x + f * Math.cos(t), py = y + f * Math.sin(t); return px > 0.3 && py > 0.3 && px < W - 0.3 && py < H - 0.3 && this.walls.every((b) => Math.hypot(Math.max(b[0] - px, 0, px - b[2]), Math.max(b[1] - py, 0, py - b[3])) > 0.3); }) }; }
  get busy(): boolean { return this.dirty || this.job !== null; }
  /** Solves to the end before returning. */
  solve(): void { this.begin(); if (this.job) drain(this.job); this.job = null; }
  /** Starts a search; `tick` carries it on a slice at a time so the page stays responsive. */
  private begin(): void { this.path = null; this.ms = 0; this.dirty = false; this.t = 0; this.free = reedsShepp(this.start, this.goal, R); this.job = this.work(); }
  private *work(): Steps<void> {
    const t0 = performance.now();
    this.path = yield* hybridAStarTask(this.world(), [...this.start], [...this.goal], { radius: R, maxExpand: 12000 });
    this.ms = performance.now() - t0; this.t = 0;
  }
  tick(dt: number): void {
    if (this.dirty && !this.dragging) this.begin();
    if (this.job && !this.dragging && slice(this.job)) this.job = null;
    if (!this.still) this.t += dt;
  }
  readouts(): [string, string][] {
    const cusps = this.path ? this.path.direction.filter((d, i) => i && d !== this.path!.direction[i - 1]).length : 0;
    return [['Route', this.path ? `${f2(this.path.length)} m` : this.busy ? 'searching' : 'no way through'], ['Shortest without walls', this.free ? `${f2(this.free.length)} m` : 'none'], ['Word', this.free ? this.free.segments.map((s) => s.turn + (s.len < 0 ? '-' : '+')).join(' ') : 'none'], ['Changes of gear', this.path ? String(cusps) : 'none'], ['Nodes opened', this.path ? String(this.path.expanded) : 'none'], ['Work time', `${f2(this.ms, 0)} ms`]];
  }
  describe(): string { return `Car parking. ${this.path ? `Route of ${f2(this.path.length)} metres` : this.busy ? 'Searching' : 'No route'}.`; }
  private car(p: Pen, at: (x: number, y: number) => number[], q: P2, s: { color?: string; fill?: string; dash?: number[]; width?: number }): void {
    const c = Math.cos(q[2]), n = Math.sin(q[2]), k = (a: number, b: number): number[] => at(q[0] + c * a - n * b, q[1] + n * a + c * b);
    p.poly([k(-0.35, 0.3), k(0.85, 0.3), k(1, 0.18), k(1, -0.18), k(0.85, -0.3), k(-0.35, -0.3)], { ...s, close: true });
    p.poly([k(0.45, 0.22), k(0.65, 0.18), k(0.65, -0.18), k(0.45, -0.22)], { ...s, fill: undefined, close: true });
    for (const [a, b] of [[0, 0.3], [0, -0.3], [0.65, 0.3], [0.65, -0.3]]) p.poly([k(a - 0.13, b), k(a + 0.13, b)], { color: s.color, width: Math.max(1.6, this.map.s * 0.07) });
  }
  draw(p: Pen): void {
    const s = Math.min((p.w - 24) / W, (p.h - 24) / H), x0 = (p.w - W * s) / 2, y0 = (p.h + H * s) / 2, at = (x: number, y: number): number[] => [x0 + x * s, y0 - y * s];
    this.map = { s, x: x0, y: y0 };
    p.poly([at(0, 0), at(W, 0), at(W, H), at(0, H)], { width: 2.4, close: true });
    for (const b of this.walls) {
      p.poly([at(b[0], b[1]), at(b[2], b[1]), at(b[2], b[3]), at(b[0], b[3])], { fill: WASH, width: 1.6, close: true });
      for (let y = b[1]; y < b[3] - 0.2; y += 0.4) p.poly([at(b[0], y), at(b[2], Math.min(b[3], y + 0.5))], { color: FAINT, width: 0.8 });
    }
    if (this.free) p.poly(sampleCurve(this.start, this.free, 0.1).map((q) => at(q[0], q[1])), { color: FAINT, width: 1.2, dash: [2, 4] });
    if (this.path) {
      const P = this.path;
      let run: number[][] = [];
      const put = (d: number): void => { p.poly(run, { color: RED, width: 2.2, dash: d < 0 ? [7, 5] : [] }); };
      P.poses.forEach((q, i) => { if (i && P.direction[i] !== P.direction[i - 1]) { put(P.direction[i - 1]); run = run.slice(-1); } run.push(at(q[0], q[1])); });
      put(P.direction[P.direction.length - 1]);
      for (let i = 10; i < P.poses.length; i += 24) this.car(p, at, P.poses[i], { color: FAINT, width: 0.8 });
    }
    this.car(p, at, this.goal, { color: INK, dash: [5, 4], fill: TINT, width: 1.6 });
    this.car(p, at, this.start, { color: FAINT, width: 1.4 });
    if (this.path && !this.dragging) { const n = this.path.poses.length, i = Math.min(n - 1, Math.floor((this.t * 45) % (n + 60))); this.car(p, at, this.path.poses[i], { color: INK, fill: '#f4f0e4', width: 1.8 }); }
    else this.car(p, at, this.start, { color: INK, fill: '#f4f0e4', width: 1.8 });
    const g = at(this.goal[0], this.goal[1]), a = at(this.start[0], this.start[1]);
    p.callout('1', Math.min(p.w - 18, g[0] + 40), Math.max(18, g[1] - 36), g[0], g[1]);
    p.callout('A', Math.max(18, a[0] - 20), Math.min(p.h - 18, a[1] - 40), a[0], a[1]);
    if (!this.path && !this.dragging && !this.busy) p.text('No way through', p.w / 2, y0 - H * s + 26, { color: RED, weight: 700, size: 15, align: 'center' });
  }
  private inv(x: number, y: number): [number, number] { return [(x - this.map.x) / this.map.s, (this.map.y - y) / this.map.s]; }
  down(x: number, y: number): void {
    const [a, b] = this.inv(x, y), d = (p: P2): number => Math.hypot(p[0] + 0.3 * Math.cos(p[2]) - a, p[1] + 0.3 * Math.sin(p[2]) - b), grab = Math.max(1.1, 26 / this.map.s);
    this.dragging = d(this.goal) < grab && d(this.goal) <= d(this.start) ? 'goal' : d(this.start) < grab ? 'start' : null;
    if (this.dragging) this.selected = this.dragging;
  }
  private put(a: number, b: number): void { const p = this[this.selected]; p[0] = Math.max(0.5, Math.min(W - 0.5, a)); p[1] = Math.max(0.5, Math.min(H - 0.5, b)); this.dirty = true; }
  move(x: number, y: number): void { if (!this.dragging) return; const [a, b] = this.inv(x, y); this.put(a, b); this.free = reedsShepp(this.start, this.goal, R); }
  up(): void { this.dragging = null; }
  key(k: string): boolean {
    const p = this[this.selected], d: Record<string, [number, number]> = { ArrowLeft: [-0.2, 0], ArrowRight: [0.2, 0], ArrowUp: [0, 0.2], ArrowDown: [0, -0.2] };
    if (d[k]) { this.put(p[0] + d[k][0], p[1] + d[k][1]); return true; }
    if (k === 's' || k === 'S') { this.selected = this.selected === 'goal' ? 'start' : 'goal'; return true; }
    if (k === '[' || k === ']') { p[2] += k === '[' ? 0.1 : -0.1; this.dirty = true; return true; }
    return false;
  }
}
