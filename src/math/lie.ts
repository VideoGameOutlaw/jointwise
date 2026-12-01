/** SO(3), SE(3) and SE(2): poses, quaternions, exponentials, logarithms and their Jacobians. */
import { Mat } from './linalg.ts';

export type V3 = [number, number, number];
/** Unit quaternion, scalar first. */
export type Quat = [number, number, number, number];
/** Row-major 3x3 rotation. */
export type R3 = number[];
export interface Pose { R: R3; p: V3 }

export const cross = (a: ArrayLike<number>, b: ArrayLike<number>): V3 =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const dot3 = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const add3 = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub3 = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul3 = (a: ArrayLike<number>, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const norm3 = (a: ArrayLike<number>): number => Math.hypot(a[0], a[1], a[2]);
export function unit3(a: ArrayLike<number>): V3 {
  const n = norm3(a);
  if (!(n > 0)) throw new Error('zero-length axis');
  return mul3(a, 1 / n);
}
export const I3 = (): R3 => [1, 0, 0, 0, 1, 0, 0, 0, 1];
export const rmul = (a: R3, b: R3): R3 => [
  a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7], a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
  a[3] * b[0] + a[4] * b[3] + a[5] * b[6], a[3] * b[1] + a[4] * b[4] + a[5] * b[7], a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
  a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7], a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
];
export const rT = (a: R3): R3 => [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
export const rot = (a: R3, v: ArrayLike<number>): V3 => [
  a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2], a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
];
export const rotT = (a: R3, v: ArrayLike<number>): V3 => [
  a[0] * v[0] + a[3] * v[1] + a[6] * v[2], a[1] * v[0] + a[4] * v[1] + a[7] * v[2], a[2] * v[0] + a[5] * v[1] + a[8] * v[2],
];
export const skew = (v: ArrayLike<number>): R3 => [0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0];
export const r3mat = (a: R3): Mat => new Mat(3, 3, a);

/** Rodrigues' formula. */
export function expSO3(w: ArrayLike<number>): R3 {
  const t2 = dot3(w, w), t = Math.sqrt(t2);
  const A = t < 1e-5 ? 1 - t2 / 6 : Math.sin(t) / t;
  const B = t < 1e-4 ? 0.5 - t2 / 24 : (1 - Math.cos(t)) / t2;
  const [x, y, z] = [w[0], w[1], w[2]];
  return [
    1 - B * (y * y + z * z), B * x * y - A * z, B * x * z + A * y,
    B * x * y + A * z, 1 - B * (x * x + z * z), B * y * z - A * x,
    B * x * z - A * y, B * y * z + A * x, 1 - B * (x * x + y * y),
  ];
}
/** Principal logarithm, |w| <= pi. Goes through the quaternion, which stays well conditioned near pi. */
export function logSO3(R: R3): V3 {
  return logQuat(quatFromR(R));
}
export function axisAngle(axis: ArrayLike<number>, th: number): R3 { return expSO3(mul3(unit3(axis), th)); }

export function quatFromR(m: R3): Quat {
  const tr = m[0] + m[4] + m[8];
  let q: Quat;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; q = [s / 4, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s]; }
  else if (m[0] > m[4] && m[0] > m[8]) { const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2; q = [(m[7] - m[5]) / s, s / 4, (m[1] + m[3]) / s, (m[2] + m[6]) / s]; }
  else if (m[4] > m[8]) { const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2; q = [(m[2] - m[6]) / s, (m[1] + m[3]) / s, s / 4, (m[5] + m[7]) / s]; }
  else { const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2; q = [(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, s / 4]; }
  return quatNormalize(q);
}
export function quatNormalize(q: ArrayLike<number>): Quat {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(n > 0)) throw new Error('zero quaternion');
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}
export function rFromQuat(q: ArrayLike<number>): R3 {
  const [w, x, y, z] = quatNormalize(q);
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}
export const quatMul = (a: ArrayLike<number>, b: ArrayLike<number>): Quat => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];
export const quatConj = (q: ArrayLike<number>): Quat => [q[0], -q[1], -q[2], -q[3]];
export function expQuat(w: ArrayLike<number>): Quat {
  const t = norm3(w), s = t < 1e-6 ? 0.5 - (t * t) / 48 : Math.sin(t / 2) / t;
  return [Math.cos(t / 2), s * w[0], s * w[1], s * w[2]];
}
export function logQuat(q0: ArrayLike<number>): V3 {
  const q = q0[0] < 0 ? [-q0[0], -q0[1], -q0[2], -q0[3]] : q0;
  const n = Math.hypot(q[1], q[2], q[3]);
  const k = n < 1e-9 ? 2 / q[0] : (2 * Math.atan2(n, q[0])) / n;
  return [k * q[1], k * q[2], k * q[3]];
}

/** Left Jacobian of SO(3). */
export function JlSO3(w: ArrayLike<number>): R3 {
  const t2 = dot3(w, w), t = Math.sqrt(t2);
  const B = t < 1e-4 ? 0.5 - t2 / 24 : (1 - Math.cos(t)) / t2;
  const C = t < 1e-3 ? 1 / 6 - t2 / 120 : (t - Math.sin(t)) / (t2 * t);
  const K = skew(w), K2 = rmul(K, K), o = I3();
  for (let i = 0; i < 9; i++) o[i] += B * K[i] + C * K2[i];
  return o;
}
export const JrSO3 = (w: ArrayLike<number>): R3 => JlSO3(mul3(w, -1));
export function JlInvSO3(w: ArrayLike<number>): R3 {
  const t2 = dot3(w, w), t = Math.sqrt(t2);
  const D = t < 1e-3 ? 1 / 12 + t2 / 720 : 1 / t2 - (1 + Math.cos(t)) / (2 * t * Math.sin(t));
  const K = skew(w), K2 = rmul(K, K), o = I3();
  for (let i = 0; i < 9; i++) o[i] += -0.5 * K[i] + D * K2[i];
  return o;
}
export const JrInvSO3 = (w: ArrayLike<number>): R3 => JlInvSO3(mul3(w, -1));

export const poseId = (): Pose => ({ R: I3(), p: [0, 0, 0] });
export const pmul = (a: Pose, b: Pose): Pose => ({ R: rmul(a.R, b.R), p: add3(a.p, rot(a.R, b.p)) });
export const pinvert = (a: Pose): Pose => { const R = rT(a.R); return { R, p: mul3(rot(R, a.p), -1) }; };
export const papply = (a: Pose, v: ArrayLike<number>): V3 => add3(a.p, rot(a.R, v));

/** SE(3) exponential of the twist [w, v]. */
export function expSE3(x: ArrayLike<number>): Pose {
  const w: V3 = [x[0], x[1], x[2]];
  return { R: expSO3(w), p: rot(JlSO3(w), [x[3], x[4], x[5]]) };
}
export function logSE3(T: Pose): number[] {
  const w = logSO3(T.R);
  return [...w, ...rot(JlInvSO3(w), T.p)];
}

/** SE(2) as [x, y, theta]. */
export type P2 = [number, number, number];
export const wrap = (a: number): number => {
  const r = a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));
  return r >= Math.PI ? r - 2 * Math.PI : r;
};
export function mul2(a: P2, b: P2): P2 {
  const c = Math.cos(a[2]), s = Math.sin(a[2]);
  return [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])];
}
export function inv2(a: P2): P2 {
  const c = Math.cos(a[2]), s = Math.sin(a[2]);
  return [-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])];
}
export const between2 = (a: P2, b: P2): P2 => mul2(inv2(a), b);
export const apply2 = (a: P2, x: number, y: number): [number, number] => {
  const c = Math.cos(a[2]), s = Math.sin(a[2]);
  return [a[0] + c * x - s * y, a[1] + s * x + c * y];
};
