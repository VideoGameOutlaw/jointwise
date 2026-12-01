/** Plate 5: swing-up trajectories found by iterative LQR, tracked with time-varying feedback. */
import { Mat, numJac } from '../../src/math/linalg.ts';
import { compile } from '../../src/model/model.ts';
import { CATALOG } from '../../src/model/robots.ts';
import { aba } from '../../src/dyn/dynamics.ts';
import { abaDerivatives } from '../../src/dyn/derivatives.ts';
import { ilqr, type IlqrResult, type OCP } from '../../src/opt/ilqr.ts';
import { lqrContinuous } from '../../src/ctl/lqr.ts';
import { FAINT, INK, PALE, RED, WASH, type Pen } from './pen.ts';
import { f2, type Control, type Plate } from './plate.ts';

export interface SwingPlan { r: IlqrResult; h: number; up: Float64Array; K: Mat; n: number; ms: number; f: (x: ArrayLike<number>, u: number) => Float64Array; umax: number; done: boolean; iterations: number; /** runs a few more iterations */ improve(): void }
const BUILD: Record<string, { links: number; N: number; h: number; umax: number; len: number; cap: number }> = { 'cart-pole': { links: 1, N: 110, h: 0.0275, umax: 12, len: 0.6, cap: 80 }, 'double-cart-pole': { links: 2, N: 180, h: 0.0225, umax: 20, len: 0.6, cap: 140 } };
const ROUND = 2;

export function planSwing(name: string, limit: number): SwingPlan {
  const m = compile(CATALOG[name]()), n = m.nv, cfg = BUILD[name], h = cfg.h, up = new Float64Array(2 * n);
  up[1] = Math.PI;
  const f = (x: ArrayLike<number>, u: number): Float64Array => { const a = Array.from(x), t = new Float64Array(n); t[0] = u; return Float64Array.from([...a.slice(n), ...aba(m, a.slice(0, n), a.slice(n), t)]); };
  // explicit midpoint: smooth, second order, cheap
  const step = (x: Float64Array, u: ArrayLike<number>): Float64Array => { const k = f(x, u[0]), mid = x.map((v, i) => v + 0.5 * h * k[i]), k2 = f(mid, u[0]); return x.map((v, i) => v + h * k2[i]); };
  const cont = (x: Float64Array, u: number): { A: Mat; B: Mat; f: Float64Array } => {
    const t = new Float64Array(n); t[0] = u;
    const d = abaDerivatives(m, x.slice(0, n), x.slice(n), t), A = new Mat(2 * n, 2 * n), B = new Mat(2 * n, 1);
    A.setBlock(0, n, Mat.eye(n)); A.setBlock(n, 0, d.dq); A.setBlock(n, n, d.dqd); B.setBlock(n, 0, d.dtau.block(0, 0, n, 1));
    return { A, B, f: Float64Array.from([...x.slice(n), ...d.qdd]) };
  };
  const lin = (x: Float64Array, u: number): { A: Mat; B: Mat } => {
    const a = cont(x, u), b = cont(x.map((v, i) => v + 0.5 * h * a.f[i]), u), I = Mat.eye(2 * n);
    return { A: I.plus(b.A.mul(I.plus(a.A, 0.5 * h)), h), B: b.B.scale(h).plus(b.A.mul(a.B), 0.5 * h * h) };
  };
  let memo: { x: Float64Array; u: number; r: { A: Mat; B: Mat } } | null = null;
  const at = (x: Float64Array, u: Float64Array): { A: Mat; B: Mat } => { if (!memo || memo.x !== x || memo.u !== u[0]) memo = { x, u: u[0], r: lin(x, u[0]) }; return memo.r; };
  const qf = [...new Array<number>(n).fill(400), ...new Array<number>(n).fill(60)], cx = new Mat(4, 2 * n), cu = new Mat(4, 1, [1, -1, 0, 0]);
  cx.set(2, 0, 1); cx.set(3, 0, -1);
  const problem: OCP = { nx: 2 * n, nu: 1, N: cfg.N, step, fx: (x, u) => at(x, u).A, fu: (x, u) => at(x, u).B, Q: Mat.diag(qf.map((_, i) => (i === 0 ? 0.05 : 0.001))), R: Mat.eye(1, 2e-3), Qf: Mat.diag(qf), xref: up, con: (x, u) => [u[0] - limit, -limit - u[0], x[0] - 1.6, -1.6 - x[0]], conJac: () => ({ cx, cu }) };
  const round = (u: ArrayLike<number>[], it: number): IlqrResult => ilqr(problem, new Float64Array(2 * n), u, { maxIter: it, outer: 1, rho: 5, tol: 1e-6 });
  const A = numJac((x) => f(x, 0), up), B = numJac((u) => f(up, u[0]), [0]);
  const t0 = performance.now();
  const plan: SwingPlan = {
    r: round(Array.from({ length: cfg.N }, (_, k) => [2 * Math.sin(k * h * 4)]), ROUND), h, up, n, f, umax: limit, ms: 0, done: false, iterations: ROUND, K: lqrContinuous(A, B, Mat.eye(2 * n), Mat.eye(1, 0.1)).K,
    improve: () => {
      const t1 = performance.now(), before = plan.r.cost;
      plan.r = round(plan.r.u, ROUND);
      plan.iterations += ROUND; plan.ms += performance.now() - t1;
      plan.done = plan.iterations >= cfg.cap || (plan.iterations > 20 && Math.abs(before - plan.r.cost) < 2e-4 * plan.r.cost);
    },
  };
  plan.ms = performance.now() - t0;
  return plan;
}
/** Runs a plan to completion. */
export function finish(p: SwingPlan): SwingPlan { while (!p.done) p.improve(); return p; }

export class SwingPlate implements Plate {
  id = 'swing';
  title = 'Swing';
  steps = ['Choose a machine and press Solve.', 'Only the cart has a motor. Iterative LQR shapes the red path until it ends upright.', 'Nudge the pole at any time; feedback brings it back if the motor is strong enough.'];
  machine = 'cart-pole';
  limit = 12;
  plan: SwingPlan | null = null;
  x: Float64Array = new Float64Array(4);
  t = 0;
  u = 0;
  failed = false;
  private strobe: Float64Array[] = [];
  readonly controls: Control[];
  constructor() {
    this.controls = [
      { kind: 'select', id: 'machine', label: 'Machine', options: [['cart-pole', 'One pole'], ['double-cart-pole', 'Two poles']], get: () => this.machine, set: (v) => { this.machine = v; this.limit = BUILD[v].umax; this.plan = null; this.x = new Float64Array(2 * (1 + BUILD[v].links)); this.strobe = []; } },
      { kind: 'range', id: 'limit', label: 'Motor limit', min: 4, max: 30, step: 1, get: () => this.limit, set: (v) => { this.limit = v; this.plan = null; }, unit: 'N' },
      { kind: 'button', id: 'solve', label: 'Solve', press: () => this.solve() },
      { kind: 'button', id: 'again', label: 'Play again', press: () => this.replay() },
      { kind: 'button', id: 'nudge', label: 'Nudge the pole', press: () => this.nudge() },
    ];
  }
  solve(): void { this.plan = planSwing(this.machine, this.limit); this.replay(); }
  replay(): void { if (!this.plan) return; this.x = new Float64Array(2 * this.plan.n); this.t = 0; this.strobe = []; this.failed = false; }
  nudge(): void { this.x[this.x.length / 2 + 1] += 0.8; }
  private control(x: Float64Array): number {
    const p = this.plan as SwingPlan, k = Math.floor(this.t / p.h), sat = (v: number): number => Math.max(-p.umax, Math.min(p.umax, v));
    if (k < p.r.u.length) { const e = x.map((v, i) => v - p.r.x[k][i]); return sat(p.r.u[k][0] + p.r.K[k].mulv(e)[0]); }
    const e = x.map((v, i) => { const d = v - p.up[i]; return i > 0 && i < p.n ? Math.atan2(Math.sin(d), Math.cos(d)) : d; });
    return sat(-p.K.mulv(e)[0]);
  }
  tick(dt: number): void {
    if (!this.plan || this.failed) return;
    if (!this.plan.done) { this.plan.improve(); if (this.plan.done) this.replay(); return; }
    const n = Math.max(1, Math.round(dt / 2.5e-3)), h = dt / n;
    for (let i = 0; i < n; i++) {
      this.u = this.control(this.x);
      const f = this.plan.f, u = this.u, ax = (k: Float64Array, s: number): Float64Array => this.x.map((v, j) => v + s * k[j]), k1 = f(this.x, u), k2 = f(ax(k1, h / 2), u), k3 = f(ax(k2, h / 2), u), k4 = f(ax(k3, h), u);
      this.x = this.x.map((v, j) => v + (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
      this.t += h;
    }
    if (Math.abs(this.x[0]) > 4 || !this.x.every(Number.isFinite)) { this.failed = true; }
    if (this.t < this.plan.h * this.plan.r.u.length && this.t - 0.11 * this.strobe.length > 0) this.strobe.push(this.x.slice());
  }
  get upright(): boolean { const n = this.x.length / 2; let a = 0; for (let i = 1; i < n; i++) { a += this.x[i]; if (Math.cos(a) > -0.98) return false; } return true; }
  readouts(): [string, string][] {
    const p = this.plan;
    return [['State', this.failed ? 'left the rail' : !p ? 'press Solve' : !p.done ? 'solving' : this.upright ? 'balanced' : 'swinging'], ['Solved in', p ? `${f2(p.ms, 0)} ms` : 'none'], ['Iterations', p ? String(p.iterations) : 'none'], ['Plan misses by', p ? f2(Math.hypot(...p.r.x[p.r.x.length - 1].map((v, i) => v - p.up[i])), 3) : 'none'], ['Force', `${f2(this.u, 1)} N`], ['Time', `${f2(this.t)} s`]];
  }
  describe(): string { return `Cart with ${BUILD[this.machine].links} poles. ${this.readouts()[0][1]}.`; }
  private tips(x: ArrayLike<number>): [number, number][] {
    const n = x.length / 2, L = BUILD[this.machine].len, o: [number, number][] = [[x[0], 0]];
    let a = 0;
    for (let i = 1; i < n; i++) { a += x[i]; o.push([o[i - 1][0] + L * Math.sin(a), o[i - 1][1] - L * Math.cos(a)]); }
    return o;
  }
  draw(p: Pen): void {
    const reach = BUILD[this.machine].links * 0.6 + 0.2, s = Math.min(p.w / 4.4, (p.h - 110) / (2 * reach)), cx = p.w / 2, cy = Math.max(20 + reach * s, (p.h - 100) / 2), at = (a: [number, number]): [number, number] => [cx + a[0] * s, cy - a[1] * s];
    p.poly([[cx - 2 * s, cy], [cx + 2 * s, cy]], { width: 3, color: PALE });
    for (let i = -8; i <= 8; i++) p.poly([[cx + i * 0.25 * s, cy + 3], [cx + i * 0.25 * s, cy + (i % 4 ? 7 : 12)]], { color: FAINT, width: 1 });
    this.strobe.forEach((x, i) => { const T = this.tips(x).map(at); p.poly(T, { color: FAINT, width: 1, alpha: 0.35 + (0.5 * i) / this.strobe.length }); const e = T[T.length - 1]; p.circle(e[0], e[1], 3, { color: FAINT, width: 1 }); });
    if (this.plan) p.poly(this.plan.r.x.map((x) => { const T = this.tips(x); return at(T[T.length - 1]); }), { color: RED, dash: [4, 4], width: 1.3 });
    const T = this.tips(this.x).map(at), [x, y] = T[0];
    p.poly([[x - 26, y - 13], [x + 26, y - 13], [x + 26, y + 13], [x - 26, y + 13]], { fill: WASH, width: 1.8, close: true });
    p.circle(x - 15, y + 13, 5, { fill: '#f4f0e4', width: 1.5 }); p.circle(x + 15, y + 13, 5, { fill: '#f4f0e4', width: 1.5 });
    for (let i = 1; i < T.length; i++) {
      const [a, b] = [T[i - 1], T[i]], d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = (-(b[1] - a[1]) / d) * 4, ny = ((b[0] - a[0]) / d) * 4;
      p.poly([[a[0] + nx, a[1] + ny], [b[0] + nx, b[1] + ny], [b[0] - nx, b[1] - ny], [a[0] - nx, a[1] - ny]], { fill: '#f4f0e4', width: 1.6, close: true });
      p.circle(b[0], b[1], 8, { fill: INK, width: 0 }); p.circle(a[0], a[1], 4, { fill: '#f4f0e4', width: 1.6 });
    }
    if (Math.abs(this.u) > 0.2) p.arrow(x + Math.sign(this.u) * 30, y, x + Math.sign(this.u) * (30 + Math.min(60, Math.abs(this.u) * 4)), y, { color: RED, width: 2.4 });
    // force strip chart
    const bx = 34, bw = p.w - 50, by = p.h - 44, bh = 26;
    p.poly([[bx, by], [bx + bw, by]], { color: FAINT, width: 1 });
    for (const sgn of [1, -1]) p.poly([[bx, by - sgn * bh], [bx + bw, by - sgn * bh]], { color: PALE, width: 1, dash: [3, 4] });
    p.text('N', 14, by + 4, { size: 11, weight: 700 }); p.text(String(this.limit), bx - 4, by - bh + 4, { size: 10, align: 'right' }); p.text(`-${this.limit}`, bx - 4, by + bh + 4, { size: 10, align: 'right' });
    if (this.plan) {
      const U = this.plan.r.u, TT = U.length * this.plan.h;
      p.poly(U.map((v, i) => [bx + (bw * i) / U.length, by - (bh * v[0]) / this.limit]), { width: 1.5 });
      if (this.t < TT) p.poly([[bx + (bw * this.t) / TT, by - bh], [bx + (bw * this.t) / TT, by + bh]], { color: RED, width: 1.5 });
    } else p.text('Press Solve', cx, by - 34, { align: 'center', weight: 700, color: RED, size: 14 });
  }
  key(k: string): boolean { if (k === 'Enter') { this.solve(); return true; } if (k === ' ') { this.replay(); return true; } if (k === 'p' || k === 'P') { this.nudge(); return true; } return false; }
}
