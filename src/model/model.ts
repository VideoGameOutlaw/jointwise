/** Robot tree: description format, validation, and configuration-space operations. */
import { type Pose, type V3, type R3, add3, axisAngle, expQuat, expSE3, I3, logQuat, logSE3, pinvert, pmul, quatConj, quatMul, quatNormalize, rFromQuat, rmul, rT, sub3, rotT, unit3, poseId } from '../math/lie.ts';
import type { Rng } from '../math/rng.ts';

export type JointType = 'fixed' | 'revolute' | 'prismatic' | 'spherical' | 'floating';

export type ShapeSpec =
  | { type: 'box'; size: V3; xyz?: V3; rpy?: V3 }
  | { type: 'sphere'; radius: number; xyz?: V3; rpy?: V3 }
  | { type: 'capsule'; radius: number; length: number; xyz?: V3; rpy?: V3 }
  | { type: 'cylinder'; radius: number; length: number; xyz?: V3; rpy?: V3 };

export interface LinkSpec {
  name: string;
  mass?: number;
  com?: V3;
  /** ixx, iyy, izz, ixy, ixz, iyz about the centre of mass */
  inertia?: [number, number, number, number, number, number];
  shapes?: ShapeSpec[];
}
export interface JointSpec {
  name: string;
  type: JointType;
  parent: string;
  child: string;
  xyz?: V3;
  rpy?: V3;
  axis?: V3;
  lower?: number;
  upper?: number;
  effort?: number;
  velocity?: number;
  damping?: number;
}
export interface FrameSpec { name: string; link: string; xyz?: V3; rpy?: V3 }
export interface LoopSpec { name: string; linkA: string; pointA: V3; linkB: string; pointB: V3 }
/** The Jointwise robot description. Plain JSON. */
export interface RobotSpec {
  name: string;
  gravity?: V3;
  links: LinkSpec[];
  joints: JointSpec[];
  frames?: FrameSpec[];
  loops?: LoopSpec[];
  /** Joint between the world and the root link. Default fixed. */
  base?: 'fixed' | 'floating';
}

export interface Body {
  name: string;
  jointName: string;
  type: JointType;
  parent: number;
  tree: Pose;
  axis: V3;
  iq: number; nq: number;
  iv: number; nv: number;
  mass: number;
  com: V3;
  /** Rotational inertia about the centre of mass, body axes. */
  Ic: R3;
  lower: number; upper: number; effort: number; velocity: number; damping: number;
  shapes: ShapeSpec[];
}
export interface Frame { name: string; body: number; pose: Pose }
export interface Loop { name: string; bodyA: number; pointA: V3; bodyB: number; pointB: V3 }
export interface Model {
  name: string;
  gravity: V3;
  bodies: Body[];
  frames: Frame[];
  loops: Loop[];
  nq: number;
  nv: number;
  /** body that owns velocity index i */
  dofBody: number[];
  spec: RobotSpec;
}

const NQ = { fixed: 0, revolute: 1, prismatic: 1, spherical: 4, floating: 7 } as const;
const NV = { fixed: 0, revolute: 1, prismatic: 1, spherical: 3, floating: 6 } as const;

export function rpy(v: ArrayLike<number> = [0, 0, 0]): R3 {
  return rmul(axisAngle([0, 0, 1], v[2]), rmul(axisAngle([0, 1, 0], v[1]), axisAngle([1, 0, 0], v[0])));
}

export class ModelError extends Error {}
const fail = (m: string): never => { throw new ModelError(m); };
function vec3(v: unknown, what: string, dflt: V3): V3 {
  if (v === undefined) return [...dflt] as V3;
  if (!Array.isArray(v) || v.length !== 3 || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) fail(`${what} must be three finite numbers`);
  return [...(v as number[])] as V3;
}
function num(v: unknown, what: string, dflt: number): number {
  if (v === undefined || v === null) return dflt;
  if (typeof v !== 'number' || Number.isNaN(v)) fail(`${what} must be a number`);
  return v as number;
}

/** Validates a description and compiles it into a topologically sorted tree. */
export function compile(spec: RobotSpec): Model {
  if (typeof spec !== 'object' || spec === null || typeof spec.name !== 'string') fail('a robot needs a name');
  if (!Array.isArray(spec.links) || !Array.isArray(spec.joints)) fail('a robot needs links and joints arrays');
  if (!spec.links.length) fail('a robot needs at least one link');
  const links = new Map<string, LinkSpec>();
  for (const l of spec.links) {
    if (!l || typeof l.name !== 'string') fail('every link needs a name');
    if (links.has(l.name)) fail(`duplicate link ${l.name}`);
    links.set(l.name, l);
  }
  const jointOf = new Map<string, JointSpec>(), kids = new Map<string, JointSpec[]>(), seen = new Set<string>();
  for (const j of spec.joints) {
    if (!j || typeof j.name !== 'string') fail('every joint needs a name');
    if (seen.has(j.name)) fail(`duplicate joint ${j.name}`);
    seen.add(j.name);
    if (!Object.hasOwn(NQ, j.type)) fail(`joint ${j.name} has unknown type ${String(j.type)}`);
    if (!links.has(j.parent)) fail(`joint ${j.name}: unknown parent ${String(j.parent)}`);
    if (!links.has(j.child)) fail(`joint ${j.name}: unknown child ${String(j.child)}`);
    if (jointOf.has(j.child)) fail(`link ${j.child} has two parents; use a loop`);
    jointOf.set(j.child, j);
    kids.set(j.parent, [...(kids.get(j.parent) ?? []), j]);
  }
  const roots = spec.links.filter((l) => !jointOf.has(l.name));
  if (roots.length !== 1) fail(`expected one root link, found ${roots.length}`);
  const bodies: Body[] = [], index = new Map<string, number>();
  let nq = 0, nv = 0;
  const visit = (l: LinkSpec, parent: number, j: JointSpec): void => {
    const mass = num(l.mass, `mass of ${l.name}`, 0);
    if (!(mass >= 0) || !Number.isFinite(mass)) fail(`mass of ${l.name} must be finite and not negative`);
    const I = l.inertia ?? [0, 0, 0, 0, 0, 0];
    if (!Array.isArray(I) || I.length !== 6 || !I.every((x) => typeof x === 'number' && Number.isFinite(x))) fail(`inertia of ${l.name} must be six numbers`);
    if (I[0] < 0 || I[1] < 0 || I[2] < 0) fail(`inertia of ${l.name} has a negative diagonal`);
    const isFree = j.type === 'revolute' || j.type === 'prismatic';
    const ax = vec3(j.axis, `axis of ${j.name}`, [0, 0, 1]);
    if (isFree && !(Math.hypot(...ax) > 1e-9)) fail(`axis of ${j.name} has zero length`);
    const lower = num(j.lower, `lower of ${j.name}`, -Infinity), upper = num(j.upper, `upper of ${j.name}`, Infinity);
    if (lower > upper) fail(`joint ${j.name}: lower limit above upper limit`);
    const me = bodies.length;
    index.set(l.name, me);
    bodies.push({
      name: l.name, jointName: j.name, type: j.type, parent,
      tree: { R: rpy(vec3(j.rpy, `rpy of ${j.name}`, [0, 0, 0])), p: vec3(j.xyz, `xyz of ${j.name}`, [0, 0, 0]) },
      axis: isFree ? unit3(ax) : [0, 0, 1],
      iq: nq, nq: NQ[j.type], iv: nv, nv: NV[j.type],
      mass, com: vec3(l.com, `com of ${l.name}`, [0, 0, 0]),
      Ic: [I[0], I[3], I[4], I[3], I[1], I[5], I[4], I[5], I[2]],
      lower, upper, effort: num(j.effort, 'effort', Infinity), velocity: num(j.velocity, 'velocity', Infinity),
      damping: num(j.damping, 'damping', 0), shapes: l.shapes ?? [],
    });
    nq += NQ[j.type]; nv += NV[j.type];
    for (const k of kids.get(l.name) ?? []) visit(links.get(k.child) as LinkSpec, me, k);
  };
  const base: JointType = spec.base ?? 'fixed';
  if (base !== 'fixed' && base !== 'floating') fail('base must be fixed or floating');
  visit(roots[0], -1, { name: '(base)', type: base, parent: '', child: roots[0].name });
  if (bodies.length !== spec.links.length) fail('the joints contain a cycle');
  const look = (n: string, what: string): number => index.get(n) ?? fail(`${what}: unknown link ${n}`);
  const dofBody: number[] = [];
  bodies.forEach((b, i) => { for (let k = 0; k < b.nv; k++) dofBody.push(i); });
  return {
    name: spec.name, gravity: vec3(spec.gravity, 'gravity', [0, 0, -9.81]), bodies, nq, nv, dofBody, spec,
    frames: (spec.frames ?? []).map((f) => ({ name: f.name, body: look(f.link, `frame ${f.name}`), pose: { R: rpy(f.rpy), p: vec3(f.xyz, `frame ${f.name}`, [0, 0, 0]) } })),
    loops: (spec.loops ?? []).map((l) => ({
      name: l.name, bodyA: look(l.linkA, `loop ${l.name}`), bodyB: look(l.linkB, `loop ${l.name}`),
      pointA: vec3(l.pointA, 'pointA', [0, 0, 0]), pointB: vec3(l.pointB, 'pointB', [0, 0, 0]),
    })),
  };
}

export function frameOf(m: Model, name: string): Frame {
  const f = m.frames.find((x) => x.name === name);
  if (f) return f;
  const b = m.bodies.findIndex((x) => x.name === name);
  if (b < 0) throw new ModelError(`unknown frame ${name}`);
  return { name, body: b, pose: poseId() };
}

/** Neutral configuration: zeros and identity rotations. */
export function neutral(m: Model): Float64Array {
  const q = new Float64Array(m.nq);
  for (const b of m.bodies) {
    if (b.type === 'spherical') q[b.iq] = 1;
    if (b.type === 'floating') q[b.iq + 3] = 1;
  }
  return q;
}
export function randomConfig(m: Model, rng: Rng, span = Math.PI): Float64Array {
  const v = new Float64Array(m.nv);
  for (let i = 0; i < m.nv; i++) v[i] = rng.range(-1, 1) * span;
  const q = integrate(m, neutral(m), v, 1);
  for (const b of m.bodies) if (b.nq === 1) {
    const lo = Math.max(b.lower, -span), hi = Math.min(b.upper, span);
    if (lo > -span || hi < span) q[b.iq] = rng.range(lo, hi);
  }
  return q;
}

/** q ⊕ v·h. Rotations use the exponential of the body twist. Layout: spherical [w x y z], floating [p, w x y z]. */
export function integrate(m: Model, q: ArrayLike<number>, v: ArrayLike<number>, h: number): Float64Array {
  const o = Float64Array.from(q);
  for (const b of m.bodies) {
    const k = b.iq, i = b.iv;
    if (b.nq === 1) o[k] += h * v[i];
    else if (b.type === 'spherical') o.set(quatNormalize(quatMul([q[k], q[k + 1], q[k + 2], q[k + 3]], expQuat([h * v[i], h * v[i + 1], h * v[i + 2]]))), k);
    else if (b.type === 'floating') {
      const tw = [0, 1, 2, 3, 4, 5].map((s) => h * v[i + s]);
      const quat = [q[k + 3], q[k + 4], q[k + 5], q[k + 6]], T = expSE3(tw);
      const p = add3([q[k], q[k + 1], q[k + 2]], rotApply(quat, T.p));
      o.set(p, k);
      o.set(quatNormalize(quatMul(quat, expQuat(tw))), k + 3);
    }
  }
  return o;
}
const rotApply = (q: number[], v: V3): V3 => {
  const R = rFromQuat(q);
  return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
};
/** Tangent v with q0 ⊕ v = q1. */
export function difference(m: Model, q0: ArrayLike<number>, q1: ArrayLike<number>): Float64Array {
  const o = new Float64Array(m.nv);
  for (const b of m.bodies) {
    const k = b.iq;
    if (b.nq === 1) o[b.iv] = q1[k] - q0[k];
    else if (b.type === 'spherical') o.set(logQuat(quatMul(quatConj([q0[k], q0[k + 1], q0[k + 2], q0[k + 3]]), [q1[k], q1[k + 1], q1[k + 2], q1[k + 3]])), b.iv);
    else if (b.type === 'floating') o.set(logSE3(pmul(pinvert(floatPose(q0, k)), floatPose(q1, k))), b.iv);
  }
  return o;
}
export const floatPose = (q: ArrayLike<number>, k: number): Pose => ({ R: rFromQuat([q[k + 3], q[k + 4], q[k + 5], q[k + 6]]), p: [q[k], q[k + 1], q[k + 2]] });

/** Joint transform (child in joint frame). */
export function jointPose(b: Body, q: ArrayLike<number>): Pose {
  switch (b.type) {
    case 'revolute': return { R: axisAngle(b.axis, q[b.iq]), p: [0, 0, 0] };
    case 'prismatic': return { R: I3(), p: [b.axis[0] * q[b.iq], b.axis[1] * q[b.iq], b.axis[2] * q[b.iq]] };
    case 'spherical': return { R: rFromQuat([q[b.iq], q[b.iq + 1], q[b.iq + 2], q[b.iq + 3]]), p: [0, 0, 0] };
    case 'floating': return floatPose(q, b.iq);
    default: return poseId();
  }
}

/** World pose of every body. */
export function forwardKinematics(m: Model, q: ArrayLike<number>): Pose[] {
  const X: Pose[] = [];
  for (const b of m.bodies) {
    const local = pmul(b.tree, jointPose(b, q));
    X.push(b.parent < 0 ? local : pmul(X[b.parent], local));
  }
  return X;
}
export function framePose(m: Model, q: ArrayLike<number>, f: Frame | string): Pose {
  const fr = typeof f === 'string' ? frameOf(m, f) : f;
  return pmul(forwardKinematics(m, q)[fr.body], fr.pose);
}
export function clampToLimits(m: Model, q: Float64Array): Float64Array {
  const o = q.slice();
  for (const b of m.bodies) if (b.nq === 1) o[b.iq] = Math.min(b.upper, Math.max(b.lower, o[b.iq]));
  return o;
}
/** Pose error a→b as a world-aligned twist [w, v]. */
export function poseError(from: Pose, to: Pose): number[] {
  const w = logSE3({ R: rmul(rT(from.R), to.R), p: [0, 0, 0] });
  const ww = rotT(rT(from.R), [w[0], w[1], w[2]]);
  return [...ww, ...sub3(to.p, from.p)];
}
