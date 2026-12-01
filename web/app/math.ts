/** Re-exports and small helpers shared by the plates. */
import type { V3 } from '../../src/math/lie.ts';
import type { Model } from '../../src/model/model.ts';
import { manipulability } from '../../src/kin/ik.ts';
export { type V3, type P2, axisAngle, papply, rmul, sub3, mul2, between2, wrap } from '../../src/math/lie.ts';

/** The two longest axes of the linear-velocity manipulability ellipsoid, scaled to unit maximum. */
export function eigAxes(m: Model, q: ArrayLike<number>): [V3, V3] {
  const a = [...manipulability(m, q, 'tool', 'linear').axes].sort((x, y) => y.radius - x.radius), k = 1 / (a[0].radius || 1);
  const v = (i: number): V3 => [0, 1, 2].map((j) => a[i].dir[j] * a[i].radius * k) as V3;
  return [v(0), v(1)];
}
