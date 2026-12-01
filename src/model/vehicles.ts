/** Wheeled vehicles as control systems: differential drive, and a car pulling trailers. */
import type { P2 } from '../math/lie.ts';

/** Exact motion of a differential drive over dt at constant wheel speeds. */
export function diffDriveStep(x: P2, vl: number, vr: number, wheelBase: number, dt: number): P2 {
  const v = (vl + vr) / 2, w = (vr - vl) / wheelBase, th = x[2], a = w * dt;
  const s = Math.abs(a) < 1e-6 ? 1 - (a * a) / 6 : Math.sin(a) / a, c = Math.abs(a) < 1e-6 ? a / 2 : (1 - Math.cos(a)) / a;
  return [x[0] + v * dt * (Math.cos(th) * s - Math.sin(th) * c), x[1] + v * dt * (Math.sin(th) * s + Math.cos(th) * c), th + a];
}
export interface TrailerCar { wheelBase: number; hitches: number[] }
/** State [x, y, θ0, θ1, …]: rear axle, car heading, trailer headings. Input [speed, steering]. On-axle hitches. */
export function trailerDynamics(c: TrailerCar, s: ArrayLike<number>, u: ArrayLike<number>): number[] {
  const d = [u[0] * Math.cos(s[2]), u[0] * Math.sin(s[2]), (u[0] * Math.tan(u[1])) / c.wheelBase];
  let v = u[0];
  c.hitches.forEach((L, i) => {
    const a = s[2 + i] - s[3 + i];
    d.push((v * Math.sin(a)) / L);
    v *= Math.cos(a);
  });
  return d;
}
/** Positions of the axles, car first. */
export function trailerAxles(c: TrailerCar, s: ArrayLike<number>): [number, number][] {
  const o: [number, number][] = [[s[0], s[1]]];
  c.hitches.forEach((L, i) => { const [x, y] = o[i]; o.push([x - L * Math.cos(s[3 + i]), y - L * Math.sin(s[3 + i])]); });
  return o;
}
export function rk4(f: (x: ArrayLike<number>) => ArrayLike<number>, x: ArrayLike<number>, h: number): number[] {
  const ax = (a: ArrayLike<number>, k: ArrayLike<number>, s: number): number[] => Array.from(a, (v, i) => v + s * k[i]);
  const k1 = f(x), k2 = f(ax(x, k1, h / 2)), k3 = f(ax(x, k2, h / 2)), k4 = f(ax(x, k3, h));
  return Array.from(x, (v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}
