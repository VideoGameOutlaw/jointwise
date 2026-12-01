import test from 'node:test';
import assert from 'node:assert/strict';
import { type P2, wrap } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { advance, dubins, endpoint, reedsShepp, sampleCurve, type Segment, type Turn } from '../src/plan/curves.ts';
import { close } from './util.ts';

const rng = new Rng(41);
const reach = (a: P2, c: ReturnType<typeof dubins>, b: P2): void => { const e = endpoint(a, c); close(Math.hypot(e[0] - b[0], e[1] - b[1]), 0, 1e-6, 'position'); close(wrap(e[2] - b[2]), 0, 1e-6, 'heading'); };
const mod = (a: number): number => a - 2 * Math.PI * Math.floor(a / (2 * Math.PI));

/**
 * Dense numeric reference for three-segment paths: scan the first arc, find roots of the tangency condition by sign
 * change and bisection, and read the remaining lengths off the geometry. `signed` also allows reversing.
 */
function numeric(goal: P2, signed: boolean): number {
  let best = Infinity;
  const turns: Turn[] = ['L', 'R'], k = { L: 1, R: -1, S: 0 }, N = 4000;
  const opt = (a: number): number => (signed ? Math.min(mod(a), 2 * Math.PI - mod(a)) : mod(a) > 2 * Math.PI - 1e-7 ? 0 : mod(a));
  const centre = (p: P2, t: Turn): [number, number] => [p[0] - k[t] * Math.sin(p[2]), p[1] + k[t] * Math.cos(p[2])];
  const scan = (f: (t: number) => number, use: (t: number) => void): void => {
    const lo = signed ? -Math.PI : 0, hi = signed ? Math.PI : 2 * Math.PI;
    let a = lo, fa = f(a);
    for (let i = 1; i <= N; i++) {
      const b = lo + ((hi - lo) * i) / N, fb = f(b);
      if (fa * fb <= 0) { let x = a, y = b, fx = fa; for (let j = 0; j < 60; j++) { const m = (x + y) / 2, fm = f(m); if (fx * fm <= 0) y = m; else { x = m; fx = fm; } } use((x + y) / 2); }
      a = b; fa = fb;
    }
  };
  for (const t1 of turns) for (const t3 of turns) {
    const g = centre(goal, t3), after = (t: number): P2 => advance([0, 0, 0], { turn: t1, len: t }, 1);
    scan((t) => { const p = after(t), c: [number, number] = [g[0] - p[0], g[1] - p[1]]; return Math.cos(p[2]) * c[1] - Math.sin(p[2]) * c[0] - k[t3]; }, (t) => {
      const p = after(t), u = Math.cos(p[2]) * (g[0] - p[0]) + Math.sin(p[2]) * (g[1] - p[1]);
      if (!signed && u < -1e-9) return;
      const v = k[t3] * (goal[2] - p[2]);
      const e = endpoint([0, 0, 0], { segments: [{ turn: t1, len: t }, { turn: 'S', len: u }, { turn: t3, len: v }], length: 0, radius: 1 });
      if (Math.hypot(e[0] - goal[0], e[1] - goal[1]) < 1e-5) best = Math.min(best, Math.abs(t) + Math.abs(u) + opt(v));
    });
    if (t1 !== t3) continue;
    const t2: Turn = t1 === 'L' ? 'R' : 'L';
    scan((t) => { const c = centre(after(t), t2); return Math.hypot(c[0] - g[0], c[1] - g[1]) - 2; }, (t) => {
      const p = after(t), c = centre(p, t2);
      if (Math.abs(Math.hypot(c[0] - g[0], c[1] - g[1]) - 2) > 1e-6) return;
      const mx = (c[0] + g[0]) / 2 - c[0], my = (c[1] + g[1]) / 2 - c[1], h2 = Math.atan2(my, mx) + (k[t2] * Math.PI) / 2;
      best = Math.min(best, Math.abs(t) + opt(k[t2] * (h2 - p[2])) + opt(k[t3] * (goal[2] - h2)));
    });
  }
  return best;
}

test('Dubins: 2000 goals are reached exactly, and 60 match the dense numeric search', () => {
  for (let t = 0; t < 2000; t++) { const a: P2 = [rng.range(-3, 3), rng.range(-3, 3), rng.range(-3, 3)], b: P2 = [rng.range(-3, 3), rng.range(-3, 3), rng.range(-3, 3)], r = rng.range(0.3, 2); reach(a, dubins(a, b, r), b); }
  for (let t = 0; t < 60; t++) { const s = t % 2 ? 1.5 : 6, g: P2 = [rng.range(-s, s), rng.range(-s, s), rng.range(-3, 3)]; close(dubins([0, 0, 0], g).length, numeric(g, false), 1e-5, `goal ${g}`); }
});

test('Reeds-Shepp: 2000 goals are reached exactly, never longer than Dubins, symmetric', () => {
  for (let t = 0; t < 2000; t++) {
    const s = t % 2 ? 1 : 5, a: P2 = [0, 0, rng.range(-3, 3)], b: P2 = [rng.range(-s, s), rng.range(-s, s), rng.range(-3, 3)], c = reedsShepp(a, b);
    reach(a, c, b);
    assert.ok(c.length <= dubins(a, b).length + 1e-9);
    close(c.length, reedsShepp(b, a).length, 1e-7, 'reversal symmetry');
    assert.ok(c.segments.length <= 5);
  }
});

test('Reeds-Shepp: never longer than the numeric three-segment search, and equal when its optimum has three segments', () => {
  let same = 0;
  for (let t = 0; t < 60; t++) {
    const s = t % 2 ? 1.2 : 4, g: P2 = [rng.range(-s, s), rng.range(-s, s), rng.range(-3, 3)], c = reedsShepp([0, 0, 0], g), n = numeric(g, true);
    assert.ok(c.length <= n + 1e-5, `${c.length} > ${n}`);
    if (c.segments.length <= 3) { close(c.length, n, 1e-4, `goal ${g}`); same++; }
  }
  assert.ok(same > 20, `${same}`);
});

test('Reeds-Shepp optimality: 60000 random feasible manoeuvres never beat the closed form', () => {
  // every random word with cusps ends somewhere; the optimal length to that pose must not exceed the word's length
  let tight = 0;
  for (let t = 0; t < 60000; t++) {
    const n = 2 + rng.int(4), seg: Segment[] = [];
    for (let i = 0; i < n; i++) seg.push({ turn: (['L', 'R', 'S'] as Turn[])[rng.int(3)], len: rng.range(-1.6, 1.6) });
    let L = 0;
    for (const s of seg) L += Math.abs(s.len);
    const e = endpoint([0, 0, 0], { segments: seg, length: L, radius: 1 }), c = reedsShepp([0, 0, 0], e);
    assert.ok(c.length <= L + 1e-6, `word ${JSON.stringify(seg)} of length ${L} beats ${c.length}`);
    if (c.length > L - 1e-6) tight++;
  }
  assert.ok(tight > 500, `${tight} words were themselves optimal`);
});

test('Reeds-Shepp optimality: structured four- and five-arc words are never beaten, and many are themselves optimal', () => {
  const H = Math.PI / 2, q = (s: string, l: number[]): void => {
    const flip = rng.int(2) ? -1 : 1, seg = l.map((len, i): Segment => ({ turn: s[i] as Turn, len: flip * len }));
    const L = l.reduce((a, b) => a + Math.abs(b), 0), c = reedsShepp([0, 0, 0], endpoint([0, 0, 0], { segments: seg, length: L, radius: 1 }));
    assert.ok(c.length <= L + 1e-6, `${s} ${l} of length ${L} beats ${c.length}`);
    tight[s + l.length + (l[1] === l[2] ? '=' : '')] = (tight[s + l.length + (l[1] === l[2] ? '=' : '')] ?? 0) + (c.length > L - 1e-6 ? 1 : 0);
  };
  const tight: Record<string, number> = {};
  for (let t = 0; t < 4000; t++) {
    const a = rng.range(0, H), b = rng.range(0, H), u = rng.range(0, H);
    q('LRSLR', [a, -H, -rng.range(0, 3), -H, b]);
    q('LRLR', [a, -u, -u, b]);
    q('LRLR', [a, u, -u, -b]);
    q('LRSL', [a, -H, -rng.range(0, 3), -b]);
    q('LRSR', [a, -H, -rng.range(0, 3), -b]);
    q('RLR', [a, -u, b]);
  }
  for (const [k, n] of Object.entries(tight)) assert.ok(n > 20, `${k}: only ${n} optimal`);
});

test('sampled curves follow the heading', () => {
  const c = reedsShepp([0, 0, 0], [0, 1, 0]), p = sampleCurve([0, 0, 0], c, 0.01);
  for (let i = 1; i < p.length; i++) assert.ok(Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) <= 0.01 + 1e-9);
  close(p[p.length - 1][1], 1, 1e-6);
});
