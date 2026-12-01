/** Plate 3: a quadruped stepping under whole-body control. */
import { type V3, papply } from './math.ts';
import { compile, forwardKinematics } from '../../src/model/model.ts';
import { LEGS, quadruped } from '../../src/model/robots.ts';
import { Walker } from '../../src/ctl/wbc.ts';
import { centroidal } from '../../src/dyn/dynamics.ts';
import { FAINT, INK, RED, TINT, hull2, type Pen } from './pen.ts';
import { f2, type Control, type Plate } from './plate.ts';

export class WalkPlate implements Plate {
  id = 'walk';
  title = 'Step';
  steps = ['Choose a gait and a speed.', 'Red arrows are the ground forces the controller asks for, kept inside the friction cone.', 'Push the trunk and watch it recover.'];
  gait: 'walk' | 'trot' | 'stand' = 'walk';
  speed = 0.06;
  running = true;
  w!: Walker;
  fallen = false;
  rate = 0;
  private prints: { p: V3; leg: number }[] = [];
  private down0: number[] = [0, 0];
  private orbit = false;
  private pen: Pen | null = null;
  private static readonly model = compile(quadruped());
  readonly controls: Control[];
  constructor() {
    this.restart();
    this.controls = [
      { kind: 'select', id: 'gait', label: 'Gait', options: [['walk', 'Walk'], ['trot', 'Trot'], ['stand', 'Stand']], get: () => this.gait, set: (v) => { this.gait = v as 'walk'; this.restart(); } },
      { kind: 'range', id: 'speed', label: 'Speed', min: 0, max: 0.25, step: 0.01, get: () => this.speed, set: (v) => { this.speed = v; this.w.p.speed = v; }, unit: 'm/s' },
      { kind: 'button', id: 'push', label: 'Push sideways', press: () => this.push() },
      { kind: 'button', id: 'pause', label: 'Pause or run', press: () => { this.running = !this.running; } },
      { kind: 'button', id: 'restart', label: 'Start again', press: () => this.restart() },
    ];
  }
  restart(): void {
    const trot = this.gait === 'trot';
    this.w = new Walker(WalkPlate.model, { gait: this.gait, speed: this.speed, swing: trot ? 0.22 : 0.3, stance: trot ? 0.04 : 0.15 });
    this.prints = []; this.fallen = false; this.running = true;
  }
  /** A lateral impulse of 4 N·s on the trunk. */
  push(): void { const v = this.w.state.v, R = this.w.trunk.R, dv = 4 / 16; for (let k = 0; k < 3; k++) v[3 + k] += dv * R[3 + k]; }
  tick(dt: number): void {
    if (!this.running || this.fallen) return;
    const t0 = performance.now(), h = 2.5e-3, n = Math.min(8, Math.round(dt / h));
    let k = 0;
    for (; k < n && performance.now() - t0 < 13; k++) {
      const before = this.w.swinging.join();
      this.w.step(h);
      if (before && this.w.swinging.join() !== before) for (const i of before.split(',').map(Number)) { const X = forwardKinematics(WalkPlate.model, this.w.state.q); this.prints.push({ p: papply(X[this.w.feet[i].body], this.w.feet[i].pose.p), leg: i }); }
      if (this.w.trunk.p[2] < 0.18 || this.w.trunk.R[8] < 0.5) { this.fallen = true; break; }
    }
    this.prints = this.prints.slice(-40);
    this.rate = 0.9 * this.rate + 0.1 * ((k * h) / Math.max(dt, 1e-3));
  }
  readouts(): [string, string][] {
    const c = centroidal(WalkPlate.model, this.w.state.q, this.w.state.v), f = this.w.last?.force, fz = f ? f.reduce((s, x, i) => (i % 3 === 2 ? s + x : s), 0) : 0;
    const tau = this.w.last?.tau.reduce((m, x) => Math.max(m, Math.abs(x)), 0) ?? 0;
    return [['State', this.fallen ? 'fell over' : this.running ? 'running' : 'paused'], ['Travelled', `${f2(this.w.trunk.p[0])} m`], ['Trunk height', `${f2(this.w.trunk.p[2], 3)} m`], ['Ground force', `${f2(fz, 0)} of ${f2(c.mass * 9.81, 0)} N`], ['Peak torque', `${f2(tau, 1)} of 40 N m`], ['Playback', `${f2(this.rate, 2)} x real time`]];
  }
  describe(): string { return `Quadruped, ${this.gait}, ${this.fallen ? 'fallen' : 'upright'}, travelled ${f2(this.w.trunk.p[0])} metres.`; }
  draw(p: Pen): void {
    this.pen = p;
    const m = WalkPlate.model, q = this.w.state.q, X = forwardKinematics(m, q), { cam } = p, t = this.w.trunk.p;
    cam.fit(p.w, p.h); cam.target = [t[0], t[1], 0.2]; cam.dist = 1.4;
    p.floor(6, 0.25, Math.round(t[0] * 4) / 4, Math.round(t[1] * 4) / 4);
    for (const f of this.prints) { const z = cam.project(f.p); p.circle(z.x, z.y, 4, { color: FAINT, width: 1.1 }); }
    const feet = this.w.feet.map((f) => papply(X[f.body], f.pose.p)), stance = [0, 1, 2, 3].filter((i) => !this.w.swinging.includes(i) || feet[i][2] < 1e-3), poly = hull2(stance.map((i) => { const z = cam.project([feet[i][0], feet[i][1], 0]); return [z.x, z.y]; }));
    if (poly.length > 2) p.poly(poly, { fill: TINT, color: RED, width: 1, close: true, alpha: 0.75 });
    const c = centroidal(m, q, this.w.state.v).com, g = cam.project([c[0], c[1], 0]);
    p.circle(g.x, g.y, 5, { color: RED, width: 1.6 }); p.poly([[g.x - 8, g.y], [g.x + 8, g.y]], { color: RED, width: 1 }); p.poly([[g.x, g.y - 8], [g.x, g.y + 8]], { color: RED, width: 1 });
    p.box(X[0], [0.25, 0.1, 0.06]);
    p.box({ R: X[0].R, p: papply(X[0], [0.29, 0, 0.03]) }, [0.04, 0.06, 0.05]);
    LEGS.forEach((_, i) => {
      const hip = X[1 + 3 * i], th = X[2 + 3 * i], sh = X[3 + 3 * i];
      p.capsule(hip.p, th.p, 0.035); p.capsule(th.p, sh.p, 0.026); p.capsule(sh.p, feet[i], 0.018); p.sphere(feet[i], 0.02, { fill: this.w.swinging.includes(i) ? RED : INK });
    });
    p.flush();
    this.w.report?.active.forEach((a) => {
      const f = a.impulse.map((x) => x / 2.5e-3), o = feet[a.point];
      if (Math.hypot(...f) < 3) return;
      const s = cam.project([o[0], o[1], 0]), e = cam.project([o[0] + f[0] * 0.0022, o[1] + f[1] * 0.0022, f[2] * 0.0022]);
      p.arrow(s.x, s.y, e.x, e.y, { color: RED, width: 2 });
    });
    const tc = cam.project(X[0].p), fx = cam.project(feet[0]);
    p.callout('3', tc.x + 10, Math.max(22, tc.y - 70), tc.x, tc.y - 14);
    p.callout('2', Math.min(p.w - 18, fx.x + 46), fx.y + 18, fx.x + 4, fx.y);
    if (this.fallen) p.text('It fell. Start again.', p.w / 2, 30, { color: RED, weight: 700, size: 15, align: 'center' });
  }
  down(x: number, y: number): void { this.orbit = true; this.down0 = [x, y]; }
  move(x: number, y: number): void { if (!this.orbit || !this.pen) return; this.pen.cam.yaw -= (x - this.down0[0]) * 0.008; this.pen.cam.pitch = Math.max(0.08, Math.min(1.3, this.pen.cam.pitch + (y - this.down0[1]) * 0.006)); this.down0 = [x, y]; }
  up(): void { this.orbit = false; }
  key(k: string): boolean {
    if (k === ' ') { this.running = !this.running; return true; }
    if (k === 'p' || k === 'P') { this.push(); return true; }
    if (this.pen && (k === 'ArrowLeft' || k === 'ArrowRight')) { this.pen.cam.yaw += k === 'ArrowLeft' ? -0.08 : 0.08; return true; }
    if (k === 'ArrowUp' || k === 'ArrowDown') { this.speed = Math.max(0, Math.min(0.25, this.speed + (k === 'ArrowUp' ? 0.01 : -0.01))); this.w.p.speed = this.speed; return true; }
    return false;
  }
}
