/** Robot against world: BVH broad phase, exact narrow phase, and certified continuous checks along joint paths. */
import { type Pose, type V3, norm3, papply, pmul } from '../math/lie.ts';
import { type Model, type ShapeSpec, forwardKinematics, rpy } from '../model/model.ts';
import { aabb, proximity, radiusOf, type Box3, type Convex } from './gjk.ts';

export interface Obstacle { shape: Convex; pose: Pose; name?: string }
export function toConvex(s: ShapeSpec): { shape: Convex; local: Pose } {
  const local: Pose = { R: rpy(s.rpy), p: s.xyz ? [...s.xyz] as V3 : [0, 0, 0] };
  switch (s.type) {
    case 'box': return { shape: { kind: 'box', h: [s.size[0] / 2, s.size[1] / 2, s.size[2] / 2], r: 0 }, local };
    case 'sphere': return { shape: { kind: 'point', r: s.radius }, local };
    case 'capsule': return { shape: { kind: 'segment', half: s.length / 2, r: s.radius }, local };
    case 'cylinder': return { shape: { kind: 'cylinder', radius: s.radius, half: s.length / 2, r: 0 }, local };
  }
}

interface Node { box: Box3; left: number; right: number; item: number }
const union = (a: Box3, b: Box3): Box3 => ({ lo: [Math.min(a.lo[0], b.lo[0]), Math.min(a.lo[1], b.lo[1]), Math.min(a.lo[2], b.lo[2])], hi: [Math.max(a.hi[0], b.hi[0]), Math.max(a.hi[1], b.hi[1]), Math.max(a.hi[2], b.hi[2])] });
/** Distance between boxes; zero when they overlap. */
export function boxGap(a: Box3, b: Box3): number {
  let s = 0;
  for (let k = 0; k < 3; k++) { const g = Math.max(0, a.lo[k] - b.hi[k], b.lo[k] - a.hi[k]); s += g * g; }
  return Math.sqrt(s);
}
/** Binary bounding-volume hierarchy, median split on the widest axis. */
export class BVH {
  readonly nodes: Node[] = [];
  readonly root: number;
  constructor(boxes: Box3[]) {
    const build = (ids: number[]): number => {
      if (ids.length === 1) { this.nodes.push({ box: boxes[ids[0]], left: -1, right: -1, item: ids[0] }); return this.nodes.length - 1; }
      const box = ids.map((i) => boxes[i]).reduce(union);
      let ax = 0;
      for (let k = 1; k < 3; k++) if (box.hi[k] - box.lo[k] > box.hi[ax] - box.lo[ax]) ax = k;
      ids.sort((i, j) => boxes[i].lo[ax] + boxes[i].hi[ax] - boxes[j].lo[ax] - boxes[j].hi[ax]);
      const h = ids.length >> 1, left = build(ids.slice(0, h)), right = build(ids.slice(h));
      this.nodes.push({ box, left, right, item: -1 });
      return this.nodes.length - 1;
    };
    this.root = boxes.length ? build(boxes.map((_, i) => i)) : -1;
  }
  /** Visits items whose box lies within `reach()` of the query, nearest subtree first. */
  query(q: Box3, reach: () => number, visit: (item: number) => void): void {
    const go = (n: number): void => {
      const nd = this.nodes[n];
      if (boxGap(nd.box, q) > reach()) return;
      if (nd.item >= 0) { visit(nd.item); return; }
      const l = boxGap(this.nodes[nd.left].box, q), r = boxGap(this.nodes[nd.right].box, q);
      if (l <= r) { go(nd.left); go(nd.right); } else { go(nd.right); go(nd.left); }
    };
    if (this.root >= 0) go(this.root);
  }
}

interface RobotShape { body: number; shape: Convex; local: Pose }
export class Scene {
  readonly model: Model;
  readonly obstacles: Obstacle[];
  readonly shapes: RobotShape[];
  readonly selfPairs: [number, number][] = [];
  private readonly boxes: Box3[];
  private readonly bvh: BVH;
  /** reach[s][j]: upper bound on the distance from joint j to any point of shape s. */
  private readonly reach: number[][];
  constructor(model: Model, obstacles: Obstacle[], opt: { self?: boolean } = {}) {
    this.model = model;
    this.obstacles = obstacles;
    this.shapes = model.bodies.flatMap((b, i) => b.shapes.map((s) => ({ body: i, ...toConvex(s) })));
    this.boxes = obstacles.map((o) => aabb(o.shape, o.pose));
    this.bvh = new BVH(this.boxes);
    if (opt.self ?? true) {
      // pairs already touching in the rest pose (neighbours sharing a joint) are not tested
      const movableBetween = (a: number, b: number): number => {
        const up = (x: number): number[] => { const o: number[] = []; for (let i = x; i >= 0; i = model.bodies[i].parent) o.push(i); return o; };
        const A = up(a), B = up(b), common = A.find((x) => B.includes(x)) ?? -1;
        return [...A.slice(0, common < 0 ? undefined : A.indexOf(common)), ...B.slice(0, common < 0 ? undefined : B.indexOf(common))].filter((i) => model.bodies[i].nv && model.bodies[i].shapes.length).length;
      };
      for (let i = 0; i < this.shapes.length; i++) for (let j = 0; j < i; j++) if (this.shapes[i].body !== this.shapes[j].body && movableBetween(this.shapes[i].body, this.shapes[j].body) >= 2) this.selfPairs.push([i, j]);
    }
    this.reach = this.shapes.map((s) => {
      const r = new Array<number>(model.bodies.length).fill(0);
      let acc = norm3(s.local.p) + radiusOf(s.shape);
      for (let i = s.body; i >= 0; i = model.bodies[i].parent) {
        const b = model.bodies[i];
        r[i] = acc;
        const slide = b.type === 'prismatic' ? Math.max(Math.abs(b.lower), Math.abs(b.upper)) : 0;
        acc += norm3(b.tree.p) + (Number.isFinite(slide) ? slide : 1e3);
      }
      return r;
    });
    if (model.bodies.some((b) => b.nq > 1)) throw new Error('joint-space scenes need revolute and prismatic joints');
  }
  private shapePose(X: Pose[], i: number): Pose { const s = this.shapes[i]; return pmul(X[s.body], s.local); }
  /** Smallest signed distance to obstacles and between self pairs. `stop` allows early exit below that value. */
  clearance(q: ArrayLike<number>, stop = -Infinity): number {
    const X = forwardKinematics(this.model, q);
    let best = Infinity;
    const P = this.shapes.map((_, i) => this.shapePose(X, i));
    for (let i = 0; i < this.shapes.length && best > stop; i++) {
      const s = this.shapes[i];
      this.bvh.query(aabb(s.shape, P[i]), () => (best > stop ? Math.max(0, best) : -1), (o) => { best = Math.min(best, proximity(s.shape, P[i], this.obstacles[o].shape, this.obstacles[o].pose).d); });
    }
    for (const [i, j] of this.selfPairs) { if (best <= stop) break; best = Math.min(best, proximity(this.shapes[i].shape, P[i], this.shapes[j].shape, P[j]).d); }
    return best;
  }
  free(q: ArrayLike<number>, margin = 0): boolean { return this.clearance(q, margin) > margin; }
  /** Every distance with its shape index, all pairs, no hierarchy: the reference used by tests. */
  clearanceBrute(q: ArrayLike<number>): number {
    const X = forwardKinematics(this.model, q);
    let best = Infinity;
    this.shapes.forEach((s, i) => this.obstacles.forEach((o) => { best = Math.min(best, proximity(s.shape, this.shapePose(X, i), o.shape, o.pose).d); }));
    for (const [i, j] of this.selfPairs) best = Math.min(best, proximity(this.shapes[i].shape, this.shapePose(X, i), this.shapes[j].shape, this.shapePose(X, j)).d);
    return best;
  }
  /** Bound on how far any point of shape s can move when joint i changes by |dq_i|. */
  motionBound(s: number, dq: ArrayLike<number>): number {
    let b = 0;
    for (let i = this.shapes[s].body; i >= 0; i = this.model.bodies[i].parent) {
      const bd = this.model.bodies[i];
      if (bd.type === 'revolute') b += Math.abs(dq[bd.iv]) * this.reach[s][i];
      else if (bd.type === 'prismatic') b += Math.abs(dq[bd.iv]);
    }
    return b;
  }
  worstBound(dq: ArrayLike<number>): number {
    let w = 0;
    this.shapes.forEach((_, s) => { w = Math.max(w, this.motionBound(s, dq)); });
    return this.selfPairs.length ? 2 * w : w;
  }
  /**
   * Certified straight-edge check. Returns true only when every configuration on the segment is free: samples are
   * spaced so that the clearance ball of each covers the motion to the next.
   */
  edgeFree(a: ArrayLike<number>, b: ArrayLike<number>, margin = 0): boolean {
    const dq = Float64Array.from(a, (x, i) => b[i] - x), bound = this.worstBound(dq);
    const pt = (t: number): Float64Array => dq.map((d, i) => a[i] + t * d);
    const cover = (t: number): number => (this.clearance(pt(t)) - margin) / (bound || 1e-12);
    const r0 = cover(0), r1 = cover(1);
    if (r0 <= 0 || r1 <= 0) return false;
    const go = (t0: number, c0: number, t1: number, c1: number): boolean => {
      if (t0 + c0 >= t1 - c1) return true;
      const t = 0.5 * (t0 + c0 + t1 - c1), c = cover(t);
      if (c <= 1e-6) return false;
      return go(t0, c0, t, c) && go(t, c, t1, c1);
    };
    return go(0, r0, 1, r1);
  }
  /** Link segment end points for drawing. */
  shapeWorld(q: ArrayLike<number>): { shape: Convex; pose: Pose; origin: V3 }[] {
    const X = forwardKinematics(this.model, q);
    return this.shapes.map((s, i) => ({ shape: s.shape, pose: this.shapePose(X, i), origin: papply(X[s.body], [0, 0, 0]) }));
  }
}
