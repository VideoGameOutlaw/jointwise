/** Plate 1: drag the tool and see every inverse-kinematics solution. */
import { type V3, rmul, axisAngle, papply, eigAxes } from './math.ts';
import { compile, forwardKinematics, framePose } from '../../src/model/model.ts';
import { arm6rSpec, defaultArm, ik6r, type IK6R } from '../../src/kin/ik6r.ts';
import { manipulability } from '../../src/kin/ik.ts';
import { Scene } from '../../src/plan/scene.ts';
import { FAINT, INK, RED, TINT, type Pen } from './pen.ts';
import { f2, type Control, type Plate } from './plate.ts';

export const armModel = compile(arm6rSpec());
export const armScene = new Scene(armModel, []);
const LIMITS = { lower: armModel.bodies.slice(1).map((b) => b.lower), upper: armModel.bodies.slice(1).map((b) => b.upper) };

export function drawArm(p: Pen, q: ArrayLike<number>, accent = RED): void {
  const X = forwardKinematics(armModel, q);
  for (const s of armScene.shapeWorld(q)) p.convex(s.shape, s.pose);
  X.slice(2, 5).forEach((T, i) => p.sphere(T.p, [0.06, 0.055, 0.045][i], { width: 1.6 }));
  const hand = X[6], tip = papply(hand, [0.1, 0, 0]);
  for (const s of [1, -1]) p.later(tip, () => p.line3([papply(hand, [0.06, 0.03 * s, 0]), papply(hand, [0.1, 0.03 * s, 0]), papply(hand, [0.115, 0.018 * s, 0])], { width: 2.2, color: accent }));
}

export class ArmPlate implements Plate {
  id = 'arm';
  title = 'Reach';
  steps = ['Drag the red ring. The hand follows it.', 'Dashed figures are the other postures that reach the same point.', 'Drag the paper to look round.'];
  target: V3 = [0.5, 0.18, 0.62];
  pitch = 0.5;
  yaw = 0.2;
  roll = 0;
  limits = true;
  pick = 0;
  q: number[] = [0.2, -0.6, 1, 0, 0.3, 0];
  sols: IK6R[] = [];
  private drag: 'target' | 'orbit' | null = null;
  private last = [0, 0];
  private pen: Pen | null = null;
  readonly controls: Control[];
  constructor() {
    this.controls = [
      { kind: 'range', id: 'pitch', label: 'Hand pitch', min: -1.5, max: 1.6, step: 0.05, get: () => this.pitch, set: (v) => { this.pitch = v; this.solve(); }, unit: 'rad' },
      { kind: 'range', id: 'yaw', label: 'Hand yaw', min: -3.1, max: 3.1, step: 0.05, get: () => this.yaw, set: (v) => { this.yaw = v; this.solve(); }, unit: 'rad' },
      { kind: 'range', id: 'roll', label: 'Hand roll', min: -3.1, max: 3.1, step: 0.05, get: () => this.roll, set: (v) => { this.roll = v; this.solve(); }, unit: 'rad' },
      { kind: 'check', id: 'limits', label: 'Keep joint limits', get: () => this.limits, set: (v) => { this.limits = v; this.solve(); } },
      { kind: 'button', id: 'next', label: 'Next posture', press: () => this.next() },
    ];
    this.solve();
  }
  next(): void { if (this.sols.length) this.pick = (this.pick + 1) % this.sols.length; }
  get pose(): { R: number[]; p: V3 } { return { R: rmul(axisAngle([0, 0, 1], this.yaw), rmul(axisAngle([0, 1, 0], this.pitch), axisAngle([1, 0, 0], this.roll))), p: this.target }; }
  solve(): void {
    const prev = this.sols[this.pick];
    this.sols = ik6r(defaultArm, this.pose, this.limits ? LIMITS : undefined);
    const near = (a: number[], b: number[]): number => a.reduce((s, x, i) => s + Math.abs(Math.sin((x - b[i]) / 2)), 0);
    const from = prev?.q ?? this.q;
    this.pick = this.sols.reduce((b, s, i) => (near(s.q, from) < near(this.sols[b].q, from) ? i : b), 0);
  }
  tick(dt: number): void {
    const s = this.sols[this.pick];
    if (!s) return;
    const k = 1 - Math.exp(-9 * dt);
    this.q = this.q.map((x, i) => { const d = this.limits ? s.q[i] - x : Math.atan2(Math.sin(s.q[i] - x), Math.cos(s.q[i] - x)); return x + k * d; });
  }
  readouts(): [string, string][] {
    const s = this.sols[this.pick], w = s ? manipulability(armModel, s.q, 'tool', 'full').w : NaN;
    return [['Postures', String(this.sols.length)], ['Showing', s ? `${this.pick + 1} of ${this.sols.length}` : 'out of reach'], ['Shoulder', s?.shoulder ?? 'none'], ['Elbow', s ? (s.elbow > 0 ? 'up' : 'down') : 'none'], ['Wrist', s ? (s.wrist > 0 ? 'plain' : 'flipped') : 'none'], ['Manipulability', s ? f2(w, 4) : 'none']];
  }
  describe(): string { return `Robot arm. Target at ${this.target.map((x) => f2(x)).join(', ')} metres. ${this.sols.length} postures reach it.`; }
  draw(p: Pen): void {
    this.pen = p;
    const { cam } = p;
    cam.fit(p.w, p.h); cam.target = [0.12, 0, 0.4];
    p.floor(4, 0.25);
    // shadow drop from target to floor
    p.line3([[this.target[0], this.target[1], 0], this.target], { color: FAINT, dash: [2, 5], width: 1 });
    const t0 = cam.project([this.target[0], this.target[1], 0]);
    p.circle(t0.x, t0.y, 3, { color: FAINT, width: 1 });
    this.sols.forEach((s, i) => {
      if (i === this.pick) return;
      const X = forwardKinematics(armModel, s.q), pts: V3[] = [[0, 0, 0.4], X[2].p, X[3].p, papply(X[3], [0, 0, 0.04]), X[4].p, this.target];
      p.later(X[3].p, () => { p.line3(pts, { color: INK, dash: [6, 5], width: 1.3, alpha: 0.65 }); for (const j of [X[2].p, X[3].p, X[4].p]) { const z = cam.project(j); p.circle(z.x, z.y, 3.5, { fill: '#f4f0e4', width: 1.1, alpha: 0.8 }); } });
    });
    drawArm(p, this.q, this.sols.length ? INK : FAINT);
    p.flush();
    const s = this.sols[this.pick];
    if (s) {
      const E = eigAxes(armModel, this.q), c = framePose(armModel, this.q, 'tool').p, ring: V3[] = [];
      for (let i = 0; i <= 40; i++) { const a = (2 * Math.PI * i) / 40; ring.push([0, 1, 2].map((k) => c[k] + 0.14 * (Math.cos(a) * E[0][k] + Math.sin(a) * E[1][k])) as V3); }
      p.line3(ring, { color: RED, width: 1, alpha: 0.7, fill: TINT });
      p.line3(ring, { color: RED, width: 1 });
    }
    const t = cam.project(this.target);
    p.circle(t.x, t.y, 13, { color: RED, width: 2.4 });
    p.poly([[t.x - 19, t.y], [t.x - 8, t.y]], { color: RED, width: 1.4 }); p.poly([[t.x + 8, t.y], [t.x + 19, t.y]], { color: RED, width: 1.4 });
    const e = cam.project(forwardKinematics(armModel, this.q)[3].p);
    p.callout('1', Math.min(p.w - 20, t.x + 44), t.y - 34, t.x + 10, t.y - 9);
    if (s) p.callout('2', Math.max(20, e.x - 46), Math.max(20, e.y - 34), e.x, e.y);
    else p.text('Out of reach', t.x, t.y + 34, { color: RED, weight: 700, align: 'center' });
  }
  down(x: number, y: number): void {
    if (!this.pen) return;
    const t = this.pen.cam.project(this.target);
    this.drag = Math.hypot(t.x - x, t.y - y) < 32 ? 'target' : 'orbit';
    this.last = [x, y];
  }
  move(x: number, y: number): void {
    if (!this.drag || !this.pen) return;
    const dx = x - this.last[0], dy = y - this.last[1];
    this.last = [x, y];
    if (this.drag === 'orbit') { this.pen.cam.yaw -= dx * 0.008; this.pen.cam.pitch = Math.max(0.05, Math.min(1.4, this.pen.cam.pitch + dy * 0.006)); return; }
    this.target = this.clamp(this.pen.cam.slide(this.target, dx, dy));
    this.solve();
  }
  up(): void { this.drag = null; }
  private clamp(p: V3): V3 { return [Math.max(-1.1, Math.min(1.1, p[0])), Math.max(-1.1, Math.min(1.1, p[1])), Math.max(0.02, Math.min(1.4, p[2]))]; }
  key(k: string): boolean {
    const d: Record<string, V3> = { ArrowLeft: [0, 0.03, 0], ArrowRight: [0, -0.03, 0], ArrowUp: [0, 0, 0.03], ArrowDown: [0, 0, -0.03], PageUp: [0.03, 0, 0], PageDown: [-0.03, 0, 0] };
    if (k === 'n' || k === 'N') { this.next(); return true; }
    const v = d[k];
    if (!v) return false;
    this.target = this.clamp([this.target[0] + v[0], this.target[1] + v[1], this.target[2] + v[2]]);
    this.solve();
    return true;
  }
}
