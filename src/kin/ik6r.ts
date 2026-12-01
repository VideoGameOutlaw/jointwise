/** Closed-form inverse kinematics for six-revolute arms with a spherical wrist. Returns every solution branch. */
import { type Pose, rmul, rT, rot, sub3, mul3, axisAngle, pmul, wrap } from '../math/lie.ts';
import type { RobotSpec } from '../model/model.ts';

/**
 * Geometry: waist about z at height d1; shoulder about y offset a1 along x; upper arm a2; elbow about y; forearm d4
 * along the local x with perpendicular offset a3 along the local z; wrist x-y-x; tool d6 beyond the wrist centre.
 * At q = 0 the arm is stretched out along x.
 */
export interface Arm6R { d1: number; a1: number; a2: number; a3: number; d4: number; d6: number }

export const defaultArm: Arm6R = { d1: 0.4, a1: 0.05, a2: 0.45, a3: 0.04, d4: 0.42, d6: 0.1 };

export function fk6r(g: Arm6R, q: ArrayLike<number>): Pose {
  const y = (a: number): number[] => axisAngle([0, 1, 0], a), x = (a: number): number[] => axisAngle([1, 0, 0], a);
  let T: Pose = { R: axisAngle([0, 0, 1], q[0]), p: [0, 0, g.d1] };
  T = pmul(T, { R: y(q[1]), p: [g.a1, 0, 0] });
  T = pmul(T, { R: y(q[2]), p: [g.a2, 0, 0] });
  T = pmul(T, { R: x(q[3]), p: [g.d4, 0, g.a3] });
  T = pmul(T, { R: y(q[4]), p: [0, 0, 0] });
  T = pmul(T, { R: x(q[5]), p: [0, 0, 0] });
  return pmul(T, { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p: [g.d6, 0, 0] });
}

export interface IK6R { q: number[]; shoulder: 'front' | 'back'; elbow: 1 | -1; wrist: 1 | -1; singular: boolean }

export function ik6r(g: Arm6R, T: Pose, limits?: { lower: number[]; upper: number[] }): IK6R[] {
  const out: IK6R[] = [], ax = rot(T.R, [1, 0, 0]), pc = sub3(T.p, mul3(ax, g.d6));
  const rho = Math.hypot(pc[0], pc[1]), shoulderSingular = rho < 1e-9, base = shoulderSingular ? 0 : Math.atan2(pc[1], pc[0]);
  const L3 = Math.hypot(g.d4, g.a3), phi = Math.atan2(g.a3, g.d4);
  for (const back of [false, true]) {
    const q1 = wrap(base + (back ? Math.PI : 0));
    // in-plane coordinates: r forward, z up; a rotation about +y by t takes (1,0) to (cos t, -sin t)
    const r = (back ? -rho : rho) - g.a1, z = pc[2] - g.d1, D2 = r * r + z * z;
    let c = (D2 - g.a2 * g.a2 - L3 * L3) / (2 * g.a2 * L3);
    if (c > 1 + 1e-9 || c < -1 - 1e-9) continue;
    c = Math.min(1, Math.max(-1, c));
    const el = Math.acos(c), straight = Math.sin(el) < 1e-7;
    for (const elbow of [1, -1] as const) {
      if (straight && elbow === -1) continue;
      const e = elbow * el; // rise of the second link relative to the first
      const a = Math.atan2(z, r) - Math.atan2(L3 * Math.sin(e), g.a2 + L3 * Math.cos(e));
      const q2 = wrap(-a), q3 = wrap(-(e - phi));
      const R03 = rmul(axisAngle([0, 0, 1], q1), axisAngle([0, 1, 0], q2 + q3));
      const W = rmul(rT(R03), T.R); // Rx(q4) Ry(q5) Rx(q6)
      const s5 = Math.hypot(W[3], W[6]);
      if (s5 < 1e-8) {
        const q5 = W[0] > 0 ? 0 : Math.PI, sum = Math.atan2(W[7], W[4]);
        push(out, [q1, q2, q3, 0, q5, sum], back, elbow, 1, true);
      } else for (const w of [1, -1] as const) {
        // first column [c5, s5 s4, -s5 c4], first row [c5, s5 s6, s5 c6]
        const q5 = Math.atan2(w * s5, W[0]), q4 = Math.atan2(w * W[3], -w * W[6]), q6 = Math.atan2(w * W[1], w * W[2]);
        push(out, [q1, q2, q3, q4, q5, q6], back, elbow, w, shoulderSingular);
      }
    }
  }
  if (!limits) return out;
  const res: IK6R[] = [];
  for (const s of out) {
    const q = s.q.map((v, i) => fit(v, limits.lower[i], limits.upper[i]));
    if (q.every((v) => v !== null)) res.push({ ...s, q: q as number[] });
  }
  return res;
}
/** The 2π-image of an angle that lies inside [lo, hi] and is closest to zero, or null. */
function fit(v: number, lo: number, hi: number): number | null {
  let best: number | null = null;
  for (let k = -2; k <= 2; k++) {
    const x = v + 2 * Math.PI * k;
    if (x >= lo - 1e-12 && x <= hi + 1e-12 && (best === null || Math.abs(x) < Math.abs(best))) best = x;
  }
  return best;
}
function push(out: IK6R[], q: number[], back: boolean, elbow: 1 | -1, wrist: 1 | -1, singular: boolean): void {
  out.push({ q: q.map(wrap), shoulder: back ? 'back' : 'front', elbow, wrist, singular });
}

/** The same arm as a Jointwise description, with masses and shapes. */
export function arm6rSpec(g: Arm6R = defaultArm): RobotSpec {
  const rod = (len: number, m: number, r: number): { mass: number; com: [number, number, number]; inertia: [number, number, number, number, number, number] } =>
    ({ mass: m, com: [len / 2, 0, 0], inertia: [0.5 * m * r * r + 1e-4, (m * len * len) / 12 + (m * r * r) / 4, (m * len * len) / 12 + (m * r * r) / 4, 0, 0, 0] });
  const capsule = (len: number, radius: number, z = 0) => ({ type: 'capsule' as const, radius, length: len, xyz: [len / 2, 0, z] as [number, number, number], rpy: [0, Math.PI / 2, 0] as [number, number, number] });
  return {
    name: 'bench-arm',
    links: [
      { name: 'base', shapes: [{ type: 'cylinder', radius: 0.09, length: g.d1 * 0.8, xyz: [0, 0, g.d1 * 0.4] }] },
      { name: 'waist', mass: 4, com: [0, 0, 0], inertia: [0.02, 0.02, 0.02, 0, 0, 0] },
      { name: 'upper', ...rod(g.a2, 5, 0.05), shapes: [capsule(g.a2, 0.045)] },
      { name: 'fore', mass: 3, com: [g.d4 / 2, 0, g.a3], inertia: [0.005, 0.04, 0.04, 0, 0, 0], shapes: [capsule(g.d4, 0.035, g.a3)] },
      { name: 'wrist1', mass: 0.8, com: [0, 0, 0], inertia: [0.002, 0.002, 0.002, 0, 0, 0] },
      { name: 'wrist2', mass: 0.6, com: [0, 0, 0], inertia: [0.001, 0.001, 0.001, 0, 0, 0] },
      { name: 'hand', mass: 0.5, com: [g.d6 / 2, 0, 0], inertia: [0.0005, 0.0008, 0.0008, 0, 0, 0], shapes: [capsule(g.d6 * 0.6, 0.03)] },
    ],
    joints: [
      { name: 'q1', type: 'revolute', parent: 'base', child: 'waist', xyz: [0, 0, g.d1], axis: [0, 0, 1], lower: -3, upper: 3, effort: 200, velocity: 3 },
      { name: 'q2', type: 'revolute', parent: 'waist', child: 'upper', xyz: [g.a1, 0, 0], axis: [0, 1, 0], lower: -3.1, upper: 1.2, effort: 200, velocity: 3 },
      { name: 'q3', type: 'revolute', parent: 'upper', child: 'fore', xyz: [g.a2, 0, 0], axis: [0, 1, 0], lower: -2.8, upper: 2.8, effort: 120, velocity: 3 },
      { name: 'q4', type: 'revolute', parent: 'fore', child: 'wrist1', xyz: [g.d4, 0, g.a3], axis: [1, 0, 0], lower: -3.1, upper: 3.1, effort: 40, velocity: 5 },
      { name: 'q5', type: 'revolute', parent: 'wrist1', child: 'wrist2', axis: [0, 1, 0], lower: -2.2, upper: 2.2, effort: 40, velocity: 5 },
      { name: 'q6', type: 'revolute', parent: 'wrist2', child: 'hand', axis: [1, 0, 0], lower: -3.14, upper: 3.14, effort: 20, velocity: 5 },
    ],
    frames: [{ name: 'tool', link: 'hand', xyz: [g.d6, 0, 0] }],
  };
}
