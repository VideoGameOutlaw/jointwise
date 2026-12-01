/** Plate 2: draw posts on the floor and plan round them. */
import { type V3, papply } from './math.ts';
import { framePose } from '../../src/model/model.ts';
import { Scene, type Obstacle } from '../../src/plan/scene.ts';
import { bitStarTask, drain, pathLength, rrtConnectTask, rrtStarTask, shortcutTask, type Space, type Steps } from '../../src/plan/sampling.ts';
import { kinematicRows, pathAt, toppra, type Spline, type ToppResult } from '../../src/plan/toppra.ts';
import { certifiedSplineTask } from '../../src/opt/certify.ts';
import { FAINT, INK, RED, TINT, type Pen } from './pen.ts';
import { armModel, armScene, drawArm } from './arm.ts';
import { f2, slice, type Control, type Plate } from './plate.ts';

interface Post { x0: number; y0: number; x1: number; y1: number; h: number }
const START = [1.15, -0.35, 0.95, 0, 0.35, 0], GOAL = [-1.15, -0.35, 0.95, 0, 0.35, 0], JOINTS = armModel.bodies.slice(1);

export class RoutePlate implements Plate {
  id = 'route';
  title = 'Plan';
  steps = ['Draw a rectangle on the floor. It becomes a post.', 'Press Plan. The arm finds a way from 1 to 2.', 'The motion is timed against joint limits and then proved clear at every instant.'];
  posts: Post[] = [{ x0: 0.42, y0: -0.08, x1: 0.56, y1: 0.06, h: 0.8 }];
  height = 0.8;
  planner = 'rrt-connect';
  mode = 'draw';
  seed = 1;
  path: number[][] | null = null;
  spline: Spline | null = null;
  timing: ToppResult | null = null;
  status = 'press Plan';
  cert = '';
  took = 0;
  t = 0;
  q = [...START];
  still = false;
  private job: Steps<void> | null = null;
  private trace: V3[] = [];
  private start: V3 | null = null;
  private ghost: V3 | null = null;
  private last = [0, 0];
  private orbit = false;
  private pen: Pen | null = null;
  readonly controls: Control[];
  constructor() {
    this.controls = [
      { kind: 'button', id: 'plan', label: 'Plan', press: () => this.begin() },
      { kind: 'select', id: 'planner', label: 'Method', options: [['rrt-connect', 'RRT-Connect'], ['rrt-star', 'Informed RRT*'], ['bit-star', 'BIT*']], get: () => this.planner, set: (v) => { this.planner = v; } },
      { kind: 'select', id: 'mode', label: 'Dragging', options: [['draw', 'draws a post'], ['orbit', 'looks round']], get: () => this.mode, set: (v) => { this.mode = v; } },
      { kind: 'range', id: 'height', label: 'Post height', min: 0.2, max: 1.2, step: 0.05, get: () => this.height, set: (v) => { this.height = v; }, unit: 'm' },
      { kind: 'button', id: 'undo', label: 'Remove last post', press: () => { this.posts.pop(); this.reset(); } },
      { kind: 'button', id: 'seed', label: 'Try another seed', press: () => { this.seed++; this.begin(); } },
    ];
  }
  obstacles(): Obstacle[] { return this.posts.map((p) => ({ shape: { kind: 'box', h: [(p.x1 - p.x0) / 2, (p.y1 - p.y0) / 2, p.h / 2], r: 0 }, pose: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p: [(p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2, p.h / 2] } })); }
  reset(): void { this.job = null; this.path = null; this.spline = null; this.timing = null; this.trace = []; this.status = 'press Plan'; this.cert = ''; this.t = 0; this.q = [...START]; }
  /** Plans to the end before returning. */
  plan(): void { this.begin(); if (this.job) drain(this.job); this.job = null; }
  /** Starts planning; `tick` carries it on a slice at a time so the page stays responsive. */
  begin(): void { this.reset(); this.status = 'searching'; this.took = 0; this.job = this.work(); }
  private *work(): Steps<void> {
    const t0 = performance.now(), sc = new Scene(armModel, this.obstacles()), margin = 0.01;
    const S: Space = { lo: JOINTS.map((b) => b.lower), hi: JOINTS.map((b) => b.upper), free: (q) => sc.free(q, margin), edge: (a, b) => sc.edgeFree(a, b, margin) };
    const o = { seed: this.seed, step: 0.5 };
    const r = this.planner === 'rrt-connect' ? yield* rrtConnectTask(S, START, GOAL, { ...o, iterations: 4000 }) : this.planner === 'rrt-star' ? yield* rrtStarTask(S, START, GOAL, { ...o, iterations: 500, informed: true, goalBias: 0.2 }) : yield* bitStarTask(S, START, GOAL, { seed: this.seed, batch: 80, batches: 4 });
    if (!r.path) { this.status = S.free(START) && S.free(GOAL) ? 'no route found' : 'a post touches 1 or 2'; this.took = performance.now() - t0; return; }
    const path = yield* shortcutTask(S, r.path, 60, this.seed);
    const { spline, certificate } = yield* certifiedSplineTask(sc, path);
    this.path = path;
    this.spline = spline;
    this.cert = certificate.ok ? `proved, ${certificate.checks} checks` : 'not proved';
    const sp = spline, N = 160, grid = Array.from({ length: N + 1 }, (_, i) => (sp.length * i) / N);
    this.timing = toppra(grid, grid.map((s) => kinematicRows(sp.at(s), JOINTS.map((b) => b.velocity), JOINTS.map(() => 6))));
    this.trace = grid.map((s) => framePose(armModel, sp.at(s).q, 'tool').p);
    this.status = 'route found';
    this.took = performance.now() - t0;
  }
  tick(dt: number): void {
    if (this.job && slice(this.job)) this.job = null;
    if (!this.timing || !this.spline) return;
    this.t = this.still ? this.timing.time / 2 : (this.t + dt) % (this.timing.time + 0.8);
    this.q = this.spline.at(pathAt(this.timing, Math.min(this.t, this.timing.time))).q;
  }
  readouts(): [string, string][] {
    return [['Result', this.status], ['Posts', String(this.posts.length)], ['Joint path', this.path ? `${f2(pathLength(this.path))} rad` : 'none'], ['Duration', this.timing ? `${f2(this.timing.time)} s` : 'none'], ['Clearance', this.cert || 'none'], ['Work time', this.took ? `${f2(this.took, 0)} ms` : 'none']];
  }
  describe(): string { return `Motion planning with ${this.posts.length} posts. ${this.status}. ${this.cert}`; }
  draw(p: Pen): void {
    this.pen = p;
    p.cam.fit(p.w, p.h); p.cam.target = [0.15, 0, 0.4];
    p.floor(4, 0.25);
    if (this.start && this.ghost) {
      const a = this.start, b = this.ghost;
      p.line3([[a[0], a[1], 0], [b[0], a[1], 0], [b[0], b[1], 0], [a[0], b[1], 0], [a[0], a[1], 0]], { color: RED, dash: [5, 4], width: 1.6, fill: TINT });
    }
    for (const o of this.obstacles()) p.convex(o.shape, o.pose, { color: INK });
    for (const q of [START, GOAL]) { const s = armScene.shapeWorld(q); for (const x of s.slice(1)) if (x.shape.kind === 'segment') { const a = papply(x.pose, [0, 0, -x.shape.half]), b = papply(x.pose, [0, 0, x.shape.half]); p.later(x.pose.p, () => p.line3([a, b], { color: FAINT, dash: [5, 5], width: 1.4 })); } }
    drawArm(p, this.q);
    p.flush();
    if (this.trace.length) p.line3(this.trace, { color: RED, width: 2 });
    [START, GOAL].forEach((q, i) => { const z = p.cam.project(framePose(armModel, q, 'tool').p); p.circle(z.x, z.y, 4, { fill: RED, width: 0 }); p.callout(String(i + 1), z.x + (i ? -26 : 26), z.y - 28, z.x, z.y); });
  }
  down(x: number, y: number): void {
    this.last = [x, y];
    const g = this.pen?.cam.ground(x, y) ?? null;
    if (this.mode === 'draw' && g && Math.hypot(g[0], g[1]) < 1.5) { this.start = g; this.ghost = g; } else this.orbit = true;
  }
  move(x: number, y: number): void {
    if (!this.pen) return;
    if (this.start) { this.ghost = this.pen.cam.ground(x, y) ?? this.ghost; return; }
    if (!this.orbit) return;
    this.pen.cam.yaw -= (x - this.last[0]) * 0.008; this.pen.cam.pitch = Math.max(0.1, Math.min(1.4, this.pen.cam.pitch + (y - this.last[1]) * 0.006));
    this.last = [x, y];
  }
  addPost(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
    const c = (v: number): number => Math.max(-1, Math.min(1, v)), x0 = c(Math.min(a[0], b[0])), x1 = c(Math.max(a[0], b[0])), y0 = c(Math.min(a[1], b[1])), y1 = c(Math.max(a[1], b[1]));
    if (x1 - x0 < 0.03 || y1 - y0 < 0.03 || this.posts.length >= 12) return false;
    this.posts.push({ x0, y0, x1, y1, h: this.height });
    this.reset();
    return true;
  }
  up(): void { if (this.start && this.ghost) this.addPost(this.start, this.ghost); this.start = null; this.ghost = null; this.orbit = false; }
  key(k: string): boolean {
    if (k === 'Enter') { this.begin(); return true; }
    if (k === 'p' || k === 'P') { const a = 0.5 * ((this.posts.length * 2.4) % 2) - 0.5; return this.addPost([0.45 * Math.cos(a) - 0.06, 0.45 * Math.sin(a) - 0.06], [0.45 * Math.cos(a) + 0.06, 0.45 * Math.sin(a) + 0.06]); }
    if (k === 'Backspace' || k === 'Delete') { this.posts.pop(); this.reset(); return true; }
    if (this.pen && k.startsWith('Arrow')) { if (k === 'ArrowLeft') this.pen.cam.yaw -= 0.08; if (k === 'ArrowRight') this.pen.cam.yaw += 0.08; if (k === 'ArrowUp') this.pen.cam.pitch = Math.min(1.4, this.pen.cam.pitch + 0.05); if (k === 'ArrowDown') this.pen.cam.pitch = Math.max(0.1, this.pen.cam.pitch - 0.05); return true; }
    return false;
  }
}
