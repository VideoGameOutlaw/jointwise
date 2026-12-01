/** Hand-eye calibration and kinematic (joint offset) calibration. */
import { Mat, eigSym, solve } from '../math/linalg.ts';
import { type Pose, type V3, add3, logSO3, pmul, pinvert, quatFromR, rFromQuat, rmul, rot, rT, sub3 } from '../math/lie.ts';
import { type Model, framePose } from '../model/model.ts';
import { Graph } from './graph.ts';
import { vecSpace } from './filters.ts';

/**
 * Solves A X = X B for X from motion pairs: rotation from the quaternion eigenproblem, then linear least squares for
 * the translation. Needs at least two pairs with different rotation axes.
 */
export function handEye(A: Pose[], B: Pose[]): Pose {
  const M = new Mat(4, 4);
  A.forEach((a, i) => {
    let qa = quatFromR(a.R), qb = quatFromR(B[i].R);
    if (qa[0] < 0) qa = [-qa[0], -qa[1], -qa[2], -qa[3]];
    if (qb[0] < 0) qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
    const L = Mat.rows([[qa[0], -qa[1], -qa[2], -qa[3]], [qa[1], qa[0], -qa[3], qa[2]], [qa[2], qa[3], qa[0], -qa[1]], [qa[3], -qa[2], qa[1], qa[0]]]);
    const R = Mat.rows([[qb[0], -qb[1], -qb[2], -qb[3]], [qb[1], qb[0], qb[3], -qb[2]], [qb[2], -qb[3], qb[0], qb[1]], [qb[3], qb[2], -qb[1], qb[0]]]);
    const D = L.minus(R);
    M.setBlock(0, 0, M.plus(D.T.mul(D)));
  });
  const { w, V } = eigSym(M);
  if (w[1] < 1e-9) throw new Error('hand-eye motions must rotate about at least two axes');
  const Rx = rFromQuat(V.column(0)), H = new Mat(3, 3), g = new Float64Array(3);
  A.forEach((a, i) => {
    const C = new Mat(3, 3, a.R).minus(Mat.eye(3)), d = sub3(rot(Rx, B[i].p), a.p), t = C.tmulv(d);
    H.setBlock(0, 0, H.plus(C.T.mul(C)));
    for (let k = 0; k < 3; k++) g[k] += t[k];
  });
  const t = solve(H, g);
  return { R: Rx, p: [t[0], t[1], t[2]] };
}
/** Relative motions from absolute poses, for use with `handEye`. */
export const motions = (T: Pose[]): Pose[] => T.slice(1).map((b, i) => pmul(pinvert(T[i]), b));

/** Estimates constant joint offsets and a tool offset from measured tool positions. */
export function calibrateOffsets(m: Model, frame: string, qs: ArrayLike<number>[], measured: V3[]): { offsets: Float64Array; tool: V3; rms: number; observable: boolean[] } {
  const g = new Graph(), k = g.addVariable(vecSpace(m.nv), new Float64Array(m.nv)), t = g.addVariable(vecSpace(3), new Float64Array(3));
  qs.forEach((q, i) => g.add({ keys: [k, t], error: (v) => { const o = v[0] as Float64Array, T = framePose(m, Float64Array.from(q, (x, j) => x + o[j]), frame); return sub3(add3(T.p, rot(T.R, v[1] as Float64Array)), measured[i]).map((x) => x * 1e3); } }));
  // weak priors keep unobservable directions at zero
  g.add({ keys: [k], error: (v) => (v[0] as Float64Array).map((x) => x * 1e-2) });
  g.add({ keys: [t], error: (v) => (v[0] as Float64Array).map((x) => x * 1e-2) });
  g.optimize({ maxIter: 60 });
  const P = g.marginal(k), offsets = g.values[k] as Float64Array, tool = [...(g.values[t] as Float64Array)] as V3;
  let s = 0;
  qs.forEach((q, i) => { const T = framePose(m, Float64Array.from(q, (x, j) => x + offsets[j]), frame), d = sub3(add3(T.p, rot(T.R, tool)), measured[i]); s += d[0] ** 2 + d[1] ** 2 + d[2] ** 2; });
  return { offsets, tool, rms: Math.sqrt(s / qs.length), observable: Array.from({ length: m.nv }, (_, i) => P.at(i, i) < 1) };
}
export const rotationGap = (a: Pose, b: Pose): number => Math.hypot(...logSO3(rmul(rT(a.R), b.R)));
