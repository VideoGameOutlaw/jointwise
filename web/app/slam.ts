/** Plate 4: a lidar robot drives a loop; closing it snaps the map into place. */
import { type P2, mul2 } from './math.ts';
import { Mat } from '../../src/math/linalg.ts';
import { Rng } from '../../src/math/rng.ts';
import { driveLoop, floorPlan, odometry, scan, Slam2D, type Scan } from '../../src/est/slam2d.ts';
import { FAINT, INK, PALE, RED, TINT, type Pen } from './pen.ts';
import { f2, type Control, type Plate } from './plate.ts';

const COV = Mat.diag([4e-4, 1e-4, 7e-5]);
export class SlamPlate implements Plate {
  id = 'slam';
  title = 'Map';
  steps = ['The robot drives a lap and reads its wheels. The wheels drift.', 'When it meets a place it has seen, one match ties the ends together.', 'The whole lap shifts at once. Turn loop closure off to keep the drift.'];
  seed = 5;
  drift = 1;
  close = true;
  running = true;
  slam!: Slam2D;
  private path: P2[] = [];
  private odo: P2[] = [];
  private rng!: Rng;
  private clock = 0;
  i = 0;
  /** Poses on display, easing towards the estimate after a closure. */
  private shown: P2[] = [];
  private snap = 0;
  private flash = 0;
  private lastErr: [number, number] | null = null;
  private thin: Scan[] = [];
  private readonly walls = floorPlan();
  readonly controls: Control[];
  constructor() {
    this.restart();
    this.controls = [
      { kind: 'button', id: 'pause', label: 'Pause or run', press: () => { this.running = !this.running; } },
      { kind: 'button', id: 'restart', label: 'Start again', press: () => this.restart() },
      { kind: 'button', id: 'seed', label: 'New noise', press: () => { this.seed++; this.restart(); } },
      { kind: 'range', id: 'drift', label: 'Wheel drift', min: 0, max: 1.6, step: 0.1, get: () => this.drift, set: (v) => { this.drift = v; this.restart(); } },
      { kind: 'check', id: 'close', label: 'Close loops', get: () => this.close, set: (v) => { this.close = v; this.restart(); } },
    ];
  }
  restart(): void {
    this.rng = new Rng(this.seed); this.path = driveLoop(2); this.odo = odometry(this.path, this.rng, { bias: 0.003 * this.drift, sd: [0.02, 0.01, 0.008 * this.drift] });
    this.slam = new Slam2D({ matchOdometry: false, closeLoops: this.close });
    this.i = 0; this.clock = 0; this.shown = []; this.thin = []; this.snap = 0; this.lastErr = null; this.running = true;
  }
  advance(): void {
    if (this.i >= this.path.length) return;
    const p = this.path[this.i], s = scan(this.walls, p, { noise: 0.015, rng: this.rng }), before = this.slam.error();
    const closed = this.slam.add(this.i ? this.odo[this.i - 1] : [0, 0, 0], s, p, COV);
    this.thin.push(s.filter((_, k) => k % 4 === 0));
    this.shown.push(closed && this.i ? mul2(this.shown[this.i - 1], this.odo[this.i - 1]) : [...this.slam.poses[this.i]] as P2);
    if (closed) { this.snap = 1; this.flash = 1; if (!this.lastErr || before - this.slam.error() > 0.05) this.lastErr = [before, this.slam.error()]; }
    this.i++;
  }
  tick(dt: number): void {
    if (this.snap > 0) {
      this.snap = Math.max(0, this.snap - dt / 0.9);
      const k = 1 - Math.exp(-6 * dt);
      this.shown = this.shown.map((s, i) => { const e = this.slam.poses[i]; return this.snap === 0 ? [...e] as P2 : [s[0] + k * (e[0] - s[0]), s[1] + k * (e[1] - s[1]), s[2] + k * Math.atan2(Math.sin(e[2] - s[2]), Math.cos(e[2] - s[2]))]; });
    }
    this.flash = Math.max(0, this.flash - dt);
    if (!this.running) return;
    this.clock += dt;
    if (this.clock > (this.snap > 0.5 && this.slam.loops.length === 1 ? 0.5 : 0.07)) { this.clock = 0; this.advance(); }
  }
  readouts(): [string, string][] {
    return [['Keyframes', `${this.i} of ${this.path.length}`], ['Loops closed', String(this.slam.loops.length)], ['Map error', `${f2(this.slam.error())} m`], ['Wheels alone', `${f2(this.slam.odomError())} m`], ['Best snap', this.lastErr ? `${f2(this.lastErr[0])} to ${f2(this.lastErr[1])} m` : 'none yet']];
  }
  describe(): string { return `Mapping. ${this.i} keyframes, ${this.slam.loops.length} loops closed, error ${f2(this.slam.error())} metres.`; }
  draw(p: Pen): void {
    const s = Math.min((p.w - 36) / 17.6, (p.h - 36) / 12.6), ox = (p.w - 16 * s) / 2, oy = (p.h + 11 * s) / 2, at = (x: number, y: number): [number, number] => [ox + x * s, oy - y * s];
    for (const w of this.walls) p.poly([at(w[0], w[1]), at(w[2], w[3])], { color: PALE, width: 5 });
    const n = this.shown.length;
    p.poly(this.slam.frames.map((f) => at(f.odom[0], f.odom[1])), { color: FAINT, dash: [5, 5], width: 1.3 });
    const c = p.c;
    c.fillStyle = INK;
    for (let i = 0; i < n; i++) {
      const [x, y, th] = this.shown[i], co = Math.cos(th), si = Math.sin(th);
      for (const [a, b] of this.thin[i]) { const z = at(x + co * a - si * b, y + si * a + co * b); c.fillRect(z[0] - 0.8, z[1] - 0.8, 1.6, 1.6); }
    }
    for (const l of this.slam.loops) p.poly([at(this.shown[l.a][0], this.shown[l.a][1]), at(this.shown[l.b][0], this.shown[l.b][1])], { color: RED, width: 1.2 });
    p.poly(this.shown.map((q) => at(q[0], q[1])), { color: RED, width: 2 });
    for (let i = 0; i < n; i += 6) { const z = at(this.shown[i][0], this.shown[i][1]); p.circle(z[0], z[1], 2.4, { fill: RED, width: 0 }); }
    if (n) {
      const q = this.shown[n - 1], z = at(q[0], q[1]), r = 0.34 * s;
      if (this.flash > 0) p.circle(z[0], z[1], r + 34 * (1 - this.flash), { color: RED, width: 2, alpha: this.flash });
      p.circle(z[0], z[1], r, { fill: TINT, color: RED, width: 2 });
      p.poly([z, [z[0] + r * 1.5 * Math.cos(q[2]), z[1] - r * 1.5 * Math.sin(q[2])]], { color: RED, width: 2 });
      const o = this.slam.frames[n - 1].odom, w = at(o[0], o[1]);
      p.callout('1', Math.min(p.w - 18, w[0] + 30), Math.max(18, w[1] - 26), w[0], w[1]);
      if (this.slam.loops.length) { const l = this.slam.loops[0], a = at(this.shown[l.a][0], this.shown[l.a][1]); p.callout('2', Math.max(18, a[0] - 34), Math.min(p.h - 18, a[1] + 34), a[0], a[1]); }
    }
  }
  key(k: string): boolean { if (k === ' ') { this.running = !this.running; return true; } if (k === 'r' || k === 'R') { this.restart(); return true; } return false; }
}
