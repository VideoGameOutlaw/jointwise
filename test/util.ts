import assert from 'node:assert/strict';
import type { Mat } from '../src/math/linalg.ts';

export function near(a: ArrayLike<number>, b: ArrayLike<number>, tol: number, msg = ''): void {
  assert.equal(a.length, b.length, `${msg} length`);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) <= tol, `${msg} [${i}]: ${a[i]} vs ${b[i]} (tol ${tol})`);
}
export const nearMat = (a: Mat, b: Mat, tol: number, msg = ''): void => near(a.d, b.d, tol, msg);
export const close = (a: number, b: number, tol: number, msg = ''): void => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b} (tol ${tol})`);
export const relErr = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
  let d = 0, s = 1e-3;
  for (let i = 0; i < a.length; i++) { d = Math.max(d, Math.abs(a[i] - b[i])); s = Math.max(s, Math.abs(b[i])); }
  return d / s;
};
