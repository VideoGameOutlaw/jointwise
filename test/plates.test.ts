import test from 'node:test';
import assert from 'node:assert/strict';
import { SvgCtx } from '../scripts/svgctx.ts';
import { Pen } from '../web/app/pen.ts';
import type { Plate } from '../web/app/plate.ts';
import { ArmPlate, armModel } from '../web/app/arm.ts';
import { RoutePlate } from '../web/app/route.ts';
import { WalkPlate } from '../web/app/walk.ts';
import { SlamPlate } from '../web/app/slam.ts';
import { SwingPlate } from '../web/app/swing.ts';
import { ParkPlate } from '../web/app/park.ts';
import { framePose } from '../src/model/model.ts';
import { Scene } from '../src/plan/scene.ts';
import { Rng } from '../src/math/rng.ts';
import { near } from './util.ts';

const draw = (p: Plate, w = 760, h = 560): { pen: Pen; ctx: SvgCtx } => { const ctx = new SvgCtx(), pen = new Pen(ctx); pen.begin(w, h); p.draw(pen); assert.equal(ctx.bad, 0, `${p.id} drew a non-finite coordinate`); assert.ok(ctx.out.length > 20, p.id); return { pen, ctx }; };
const run = (p: Plate, n: number, dt = 0.02): void => { for (let i = 0; i < n; i++) p.tick(dt); };

test('camera: projection and ray casting are inverse', () => {
  const { cam } = draw(new ArmPlate()).pen, rng = new Rng(3);
  for (let t = 0; t < 100; t++) { const p = [rng.range(-1, 1), rng.range(-1, 1), 0] as [number, number, number], s = cam.project(p), g = cam.ground(s.x, s.y); assert.ok(g); near(g, p, 1e-9); }
});

test('plate 1: dragging moves the target, the arm follows, keys work', () => {
  const p = new ArmPlate();
  draw(p); run(p, 200);
  near(framePose(armModel, p.q, 'tool').p, p.target, 1e-3);
  const before = [...p.target], { pen } = draw(p), t = pen.cam.project(p.target);
  p.down(t.x, t.y); p.move(t.x + 20, t.y - 30); p.up();
  const after = pen.cam.project(p.target);
  near([after.x, after.y], [t.x + 20, t.y - 30], 1e-6);
  assert.notDeepEqual(before, p.target);
  const yaw = pen.cam.yaw;
  p.down(5, 5); p.move(40, 10); p.up();
  assert.notEqual(pen.cam.yaw, yaw);
  assert.ok(p.key('ArrowUp') && !p.key('q'));
  const i = p.pick; p.key('n'); assert.notEqual(p.pick, i);
  p.limits = false; p.solve(); assert.equal(p.sols.length, 8);
  p.target = [1.1, 1.1, 1.4]; p.solve(); draw(p); assert.equal(p.sols.length, 0); run(p, 3);
});

test('plate 2: drawn posts become obstacles, the plan is certified and collision-free', () => {
  const p = new RoutePlate(), { pen } = draw(p), a = pen.cam.project([0.3, 0.35, 0]), b = pen.cam.project([0.4, 0.45, 0]);
  p.down(a.x, a.y); p.move(b.x, b.y); draw(p); p.up();
  assert.equal(p.posts.length, 2);
  near([p.posts[1].x0, p.posts[1].y0, p.posts[1].x1, p.posts[1].y1], [0.3, 0.35, 0.4, 0.45], 1e-9);
  for (const m of ['rrt-connect', 'rrt-star', 'bit-star']) {
    p.planner = m; p.plan();
    assert.equal(p.status, 'route found', m); assert.match(p.cert, /^proved/);
    const sc = new Scene(armModel, p.obstacles());
    for (let i = 0; i <= 150; i++) assert.ok(sc.clearanceBrute(p.spline!.at((p.spline!.length * i) / 150).q) > 0);
    run(p, 60); draw(p);
  }
  assert.ok(p.key('p') && p.key('Delete') && p.key('Enter'));
  // planning in slices gives the same path as planning at once
  assert.equal(p.status, 'searching'); p.planner = 'rrt-connect'; p.begin();
  for (let i = 0; i < 5000 && p.status === 'searching'; i++) p.tick(0.02);
  const sliced = p.path; assert.ok(sliced); p.plan(); assert.deepEqual(p.path, sliced);
  p.still = true; p.tick(0.02); const q = [...p.q]; p.tick(0.02); assert.deepEqual(p.q, q);
});

test('plate 3: walks, survives a push, pauses', () => {
  const p = new WalkPlate();
  for (let i = 0; i < 500; i++) p.w.step(2.5e-3);
  p.push();
  for (let i = 0; i < 300; i++) p.w.step(2.5e-3);
  assert.ok(p.w.trunk.p[2] > 0.3 && p.w.trunk.R[8] > 0.95, `height ${p.w.trunk.p[2]}`);
  run(p, 2); draw(p);
  p.key(' '); const t = p.w.t; run(p, 2); assert.equal(p.w.t, t);
  for (const g of ['trot', 'stand']) { p.gait = g as 'trot'; p.restart(); run(p, 3); draw(p); }
});

test('plate 4: the loop closes and the drawn path converges on the estimate', () => {
  const p = new SlamPlate();
  for (let i = 0; i < 105; i++) { p.advance(); p.tick(0.005); }
  p.running = false; run(p, 120); draw(p);
  assert.ok(p.slam.loops.length >= 1 && p.slam.error() < 0.3 * p.slam.odomError());
  p.close = false; p.restart();
  for (let i = 0; i < 105; i++) p.advance();
  assert.equal(p.slam.loops.length, 0);
});

test('plate 5: both machines swing up and stay up', () => {
  for (const m of ['cart-pole', 'double-cart-pole']) {
    const p = new SwingPlate();
    draw(p);
    (p.controls[0] as { set(v: string): void }).set(m);
    p.solve();
    for (let i = 0; i < 400 && !p.plan?.done; i++) p.tick(0.02);
    run(p, 400); draw(p);
    assert.ok(p.upright && !p.failed, m);
    if (m === 'cart-pole') { p.nudge(); run(p, 250); assert.ok(p.upright, 'recovers from a nudge'); }
  }
});

test('plate 6: parks, replans after a drag, reports blocked bays', () => {
  const p = new ParkPlate();
  const settle = (): void => { for (let i = 0; i < 5000 && p.busy; i++) p.tick(0.02); assert.ok(!p.busy); };
  p.tick(0.02); assert.ok(p.readouts()[0][1] !== 'no way through'); settle(); draw(p);
  assert.ok(p.path);
  p.path.poses.forEach((q) => assert.ok(p.world().free(q)));
  const s = Math.min((760 - 24) / 12, (560 - 24) / 8), x = (760 - 12 * s) / 2 + p.goal[0] * s, y = (560 + 8 * s) / 2 - p.goal[1] * s;
  p.down(x, y); p.move(x - 40, y); p.up(); p.tick(0.02); settle();
  assert.ok(p.goal[0] < 10.4 && p.path);
  p.goal = [5, 2, 0]; p.solve(); assert.equal(p.path, null); draw(p);
  assert.ok(p.key('ArrowLeft') && p.key('s') && p.key('['));
});

test('every plate draws at phone size and describes itself', () => {
  for (const P of [ArmPlate, RoutePlate, WalkPlate, SlamPlate, SwingPlate, ParkPlate]) { const p: Plate = new P(); draw(p, 343, 340); assert.ok(p.describe().length > 20 && p.readouts().length >= 4 && p.steps.length === 3); for (const c of p.controls) if (c.kind === 'range') { const v = c.get(); c.set(c.min); c.set(v); assert.equal(c.get(), v); } }
});
