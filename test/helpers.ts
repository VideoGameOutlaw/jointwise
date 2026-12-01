import { CATALOG } from '../src/model/robots.ts';
import { compile as build, type Model } from '../src/model/model.ts';
import { aba } from '../src/dyn/dynamics.ts';

/** A catalogue robot as ẋ = f(x, u) with x = [q, v] and the first joint driven. */
export function underactuated(name: string): { m: Model; f: (x: ArrayLike<number>, u: ArrayLike<number>) => Float64Array } {
  const m = build(CATALOG[name]()), n = m.nv;
  return {
    m, f: (x, u) => {
      const a = Array.from(x), tau = new Float64Array(n);
      tau[0] = u[0];
      const qdd = aba(m, a.slice(0, n), a.slice(n), tau);
      return Float64Array.from([...a.slice(n), ...qdd]);
    },
  };
}
