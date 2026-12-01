/** Whole-body control: one QP over accelerations and contact forces, with friction cones and torque limits. */
import { Mat } from '../math/linalg.ts';
import { type Pose, type V3, papply, sub3 } from '../math/lie.ts';
import { type Frame, type Model, difference, floatPose, frameOf, neutral, poseError } from '../model/model.ts';
import { biasAcceleration, biasForce, crba, frameJacobian, kinematics } from '../dyn/dynamics.ts';
import { stepContact, type ContactPoint, type Plane, type StepReport } from '../dyn/contact.ts';
import type { State } from '../dyn/integrators.ts';
import { solveQP } from '../opt/qp.ts';
import { LEGS } from '../model/robots.ts';

export interface Task { J: Mat; /** desired J·a */ target: ArrayLike<number>; weight: number }
export interface WbcInput { contacts: Frame[]; mu: number; tasks: Task[]; posture?: { ref: ArrayLike<number>; kp: number; kd: number; weight: number }; fMax?: number }
export interface WbcResult { tau: Float64Array; qdd: Float64Array; force: Float64Array; ok: boolean; dynamicsResidual: number; iterations: number }

/** Floating base occupies the first six velocities; the rest are actuated. */
export function wholeBody(m: Model, s: State, w: WbcInput): WbcResult {
  const nv = m.nv, nc = w.contacts.length, n = nv + 3 * nc, k = kinematics(m, s.q, s.v), M = crba(m, s.q, k), h = biasForce(m, s.q, s.v);
  const Jc = new Mat(3 * nc, nv), gc = new Float64Array(3 * nc);
  w.contacts.forEach((f, i) => {
    Jc.setBlock(3 * i, 0, frameJacobian(m, k, f).block(3, 0, 3, nv));
    const b = biasAcceleration(m, k, s.v, f);
    for (let x = 0; x < 3; x++) gc[3 * i + x] = b[3 + x];
  });
  const vc = Jc.mulv(s.v), P = new Mat(n, n), q = new Float64Array(n);
  for (let i = 0; i < n; i++) P.set(i, i, i < nv ? 1e-4 : 1e-5);
  for (const t of w.tasks) {
    const JT = t.J.T, H = JT.mul(t.J).scale(t.weight), g = JT.mulv(t.target);
    for (let i = 0; i < nv; i++) { q[i] -= t.weight * g[i]; for (let j = 0; j < nv; j++) P.add(i, j, H.at(i, j)); }
  }
  if (w.posture) {
    const e = difference(m, s.q, w.posture.ref);
    for (let i = 6; i < nv; i++) { P.add(i, i, w.posture.weight); q[i] -= w.posture.weight * (w.posture.kp * e[i] - w.posture.kd * s.v[i]); }
  }
  // base rows of the equation of motion, then contact points held still (with drift damping)
  const A = new Mat(6 + 3 * nc, n), b = new Float64Array(6 + 3 * nc);
  for (let i = 0; i < 6; i++) { for (let j = 0; j < nv; j++) A.set(i, j, M.at(i, j)); for (let j = 0; j < 3 * nc; j++) A.set(i, nv + j, -Jc.at(j, i)); b[i] = -h[i]; }
  A.setBlock(6, 0, Jc);
  for (let i = 0; i < 3 * nc; i++) b[6 + i] = -gc[i] - 20 * vc[i];
  const G: Float64Array[] = [], hh: number[] = [], mu = w.mu * Math.SQRT1_2;
  for (let i = 0; i < nc; i++) {
    const o = nv + 3 * i;
    for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const r = new Float64Array(n); r[o] = x; r[o + 1] = y; r[o + 2] = -mu; G.push(r); hh.push(0); }
    const r = new Float64Array(n); r[o + 2] = -1; G.push(r); hh.push(-2);
    if (w.fMax) { const z = new Float64Array(n); z[o + 2] = 1; G.push(z); hh.push(w.fMax); }
  }
  for (const bd of m.bodies) if (bd.iv >= 6) for (let d = bd.iv; d < bd.iv + bd.nv; d++) if (Number.isFinite(bd.effort)) {
    const r = new Float64Array(n);
    for (let j = 0; j < nv; j++) r[j] = M.at(d, j);
    for (let j = 0; j < 3 * nc; j++) r[nv + j] = -Jc.at(j, d);
    G.push(r); hh.push(bd.effort - h[d]); G.push(r.map((v) => -v)); hh.push(bd.effort + h[d]);
  }
  const r = solveQP({ P, q, A, b, G: G.length ? Mat.rows(G) : undefined, h: hh }, { tol: 1e-8, maxIter: 50 });
  const qdd = r.x.slice(0, nv), force = r.x.slice(nv), full = M.mulv(qdd), jf = Jc.tmulv(force), gen = full.map((v, i) => v + h[i] - jf[i]);
  let res = 0;
  for (let i = 0; i < 6; i++) res = Math.max(res, Math.abs(gen[i]));
  const tau = gen.slice();
  for (let i = 0; i < 6; i++) tau[i] = 0;
  return { tau, qdd, force, ok: r.status === 'optimal', dynamicsResidual: res, iterations: r.iterations };
}

export interface WalkParams { swing: number; stance: number; height: number; lift: number; speed: number; yawRate: number; mu: number; gait: 'walk' | 'trot' | 'stand' }
export const defaultWalk: WalkParams = { swing: 0.32, stance: 0.08, height: 0.34, lift: 0.07, speed: 0.15, yawRate: 0, mu: 0.6, gait: 'walk' };

/** A quadruped stepping controller around `wholeBody`, plus the contact simulation it drives. */
export class Walker {
  readonly m: Model;
  readonly p: WalkParams;
  state: State;
  t = 0;
  readonly feet: Frame[];
  readonly points: ContactPoint[];
  /** Planned foothold of each foot (world). */
  foothold: V3[];
  swingFrom: V3[];
  swingTo: V3[];
  phase = 0;
  clock = 0;
  base: { p: V3; yaw: number };
  last: WbcResult | null = null;
  report: StepReport | null = null;
  readonly nominal: Float64Array;
  swinging: number[] = [];
  constructor(m: Model, p: Partial<WalkParams> = {}) {
    this.m = m;
    this.p = { ...defaultWalk, ...p };
    this.feet = LEGS.map((l) => frameOf(m, `${l}-foot`));
    this.points = this.feet.map((f) => ({ body: f.body, point: f.pose.p }));
    const q = neutral(m);
    q[2] = this.p.height;
    const c = Math.acos(this.p.height / 0.44);
    LEGS.forEach((_, i) => { q[7 + 3 * i + 1] = c; q[7 + 3 * i + 2] = -2 * c; });
    this.nominal = q;
    this.state = { q: q.slice(), v: new Float64Array(m.nv) };
    const X = kinematics(m, q).X;
    this.foothold = this.feet.map((f) => { const z = papply(X[f.body], f.pose.p); return [z[0], z[1], 0]; });
    this.state.q[2] -= papply(X[this.feet[0].body], this.feet[0].pose.p)[2];
    this.swingFrom = this.foothold.map((f) => [...f] as V3);
    this.swingTo = this.foothold.map((f) => [...f] as V3);
    this.base = { p: [0, 0, this.p.height], yaw: 0 };
  }
  /** Feet that swing in each phase of the gait. */
  private order(): number[][] { return this.p.gait === 'trot' ? [[0, 3], [1, 2]] : this.p.gait === 'walk' ? [[3], [1], [2], [0]] : [[]]; }
  private footPositions(): V3[] { const X = kinematics(this.m, this.state.q).X; return this.feet.map((f) => papply(X[f.body], f.pose.p)); }
  step(h: number): void {
    const { m, p } = this, order = this.order(), T = p.swing + p.stance, k = kinematics(m, this.state.q, this.state.v);
    if (p.gait !== 'stand') {
      this.clock += h;
      if (this.clock >= T) { this.clock -= T; this.phase = (this.phase + 1) % order.length; this.swinging = []; this.foothold = this.footPositions().map((f) => [f[0], f[1], 0]); }
    }
    const swingNow = p.gait !== 'stand' && this.clock >= p.stance ? order[this.phase] : [];
    const cycle = order.length * T;
    if (swingNow.length && !this.swinging.length) {
      const pos = this.footPositions();
      for (const i of swingNow) {
        this.swingFrom[i] = pos[i];
        // where the hip will be half a stance period after touchdown
        const ahead = p.swing + 0.5 * (cycle - p.swing), yaw = this.base.yaw + p.yawRate * ahead, c = Math.cos(yaw), s = Math.sin(yaw);
        const l = LEGS[i], hx = l[1] === 'f' ? 0.22 : -0.22, hy = l[0] === 'l' ? 0.17 : -0.17;
        this.swingTo[i] = [this.base.p[0] + p.speed * ahead * Math.cos(this.base.yaw) + c * hx - s * hy, this.base.p[1] + p.speed * ahead * Math.sin(this.base.yaw) + s * hx + c * hy, 0];
      }
      this.swinging = [...swingNow];
    }
    const stance = [0, 1, 2, 3].filter((i) => !swingNow.includes(i));
    // the reference trunk leans over the support polygon in the crawl gait, and advances at the commanded speed
    const moving = p.gait !== 'stand', c = Math.cos(this.base.yaw), s = Math.sin(this.base.yaw);
    if (moving) { this.base.yaw += p.yawRate * h; this.base.p = [this.base.p[0] + p.speed * c * h, this.base.p[1] + p.speed * s * h, p.height]; }
    const upcoming = order[this.phase], pos = this.footPositions();
    let target: V3 = [...this.base.p];
    if (p.gait === 'walk') {
      const keep = [0, 1, 2, 3].filter((i) => !upcoming.includes(i)), cen: V3 = [0, 0, 0];
      for (const i of keep) { cen[0] += pos[i][0] / keep.length; cen[1] += pos[i][1] / keep.length; }
      const lean = 0.75;
      target = [target[0] + lean * (cen[0] - target[0]), target[1] + lean * (cen[1] - target[1]), p.height];
    }
    const trunk: Frame = { name: 'trunk', body: 0, pose: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p: [0, 0, 0] } }, X = k.X[0];
    const want: Pose = { R: [c, -s, 0, s, c, 0, 0, 0, 1], p: target }, e = poseError(X, want), Jb = frameJacobian(m, k, trunk), vb = Jb.mulv(this.state.v), jb = biasAcceleration(m, k, this.state.v, trunk);
    const vref = [0, 0, moving ? p.yawRate : 0, moving ? p.speed * c : 0, moving ? p.speed * s : 0, 0];
    const tasks: Task[] = [{ J: Jb, weight: 10, target: e.map((x, i) => 120 * x + 22 * (vref[i] - vb[i]) - jb[i]) }];
    for (const i of swingNow) {
      const u = Math.min(1, (this.clock - p.stance) / p.swing), b = u * u * u * (10 - 15 * u + 6 * u * u), bd = (30 * u * u * (1 - u) * (1 - u)) / p.swing;
      const a = this.swingFrom[i], z = this.swingTo[i], lift = p.lift * 16 * u * u * (1 - u) * (1 - u), ld = (p.lift * 32 * u * (1 - u) * (1 - 2 * u)) / p.swing;
      const pd: V3 = [a[0] + b * (z[0] - a[0]), a[1] + b * (z[1] - a[1]), a[2] + b * (z[2] - 0.004 - a[2]) + lift], vd = [bd * (z[0] - a[0]), bd * (z[1] - a[1]), bd * (z[2] - 0.004 - a[2]) + ld];
      const J = frameJacobian(m, k, this.feet[i]).block(3, 0, 3, m.nv), v = J.mulv(this.state.v), jd = biasAcceleration(m, k, this.state.v, this.feet[i]), er = sub3(pd, pos[i]);
      tasks.push({ J, weight: 10, target: er.map((x, d) => 400 * x + 40 * (vd[d] - v[d]) - jd[3 + d]) });
    }
    this.last = wholeBody(m, this.state, { contacts: stance.map((i) => this.feet[i]), mu: p.mu, tasks, posture: { ref: this.nominal, kp: 40, kd: 8, weight: 0.01 }, fMax: 400 });
    const planes: Plane[] = [{ n: [0, 0, 1], d: 0, mu: p.mu }];
    this.report = stepContact(m, this.state, h, this.last.ok ? this.last.tau : new Float64Array(m.nv), this.points, planes);
    this.state = this.report.state;
    this.t += h;
  }
  get trunk(): Pose { return floatPose(this.state.q, 0); }
}
