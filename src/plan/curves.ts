/** Exact shortest Dubins and Reeds-Shepp curves. */
import { type P2, wrap } from '../math/lie.ts';

export type Turn = 'L' | 'S' | 'R';
/** Signed arc length in units of the turning radius; negative is reverse. */
export interface Segment { turn: Turn; len: number }
export interface Curve { segments: Segment[]; length: number; radius: number }

const TAU = 2 * Math.PI;
const mod = (a: number): number => { const r = a - TAU * Math.floor(a / TAU); return r >= TAU - 1e-12 ? 0 : r; };

export function advance(x: P2, s: Segment, radius: number): P2 {
  const l = s.len;
  if (s.turn === 'S') return [x[0] + radius * l * Math.cos(x[2]), x[1] + radius * l * Math.sin(x[2]), x[2]];
  const k = s.turn === 'L' ? 1 : -1, th = x[2] + k * l;
  return [x[0] + (radius * (Math.sin(th) - Math.sin(x[2]))) / k, x[1] - (radius * (Math.cos(th) - Math.cos(x[2]))) / k, th];
}
export function endpoint(x: P2, c: Curve): P2 {
  let p: P2 = [...x];
  for (const s of c.segments) p = advance(p, s, c.radius);
  return [p[0], p[1], wrap(p[2])];
}
export function sampleCurve(x: P2, c: Curve, step: number): P2[] {
  const out: P2[] = [[...x]];
  let p: P2 = [...x];
  for (const s of c.segments) {
    const n = Math.max(1, Math.ceil((Math.abs(s.len) * c.radius) / step));
    for (let i = 1; i <= n; i++) out.push(advance(p, { turn: s.turn, len: (s.len * i) / n }, c.radius));
    p = advance(p, s, c.radius);
  }
  return out;
}
function local(a: P2, b: P2, r: number): [number, number, number] {
  const dx = (b[0] - a[0]) / r, dy = (b[1] - a[1]) / r, c = Math.cos(a[2]), s = Math.sin(a[2]);
  return [c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])];
}

export function dubins(a: P2, b: P2, radius = 1): Curve {
  const [x, y, phi] = local(a, b, radius);
  let best: Segment[] = [], bl = Infinity;
  const tryIt = (turns: string, t: number, p: number, q: number): void => {
    const l = t + p + q;
    if (l < bl) { bl = l; best = [{ turn: turns[0] as Turn, len: t }, { turn: turns[1] as Turn, len: p }, { turn: turns[2] as Turn, len: q }]; }
  };
  // circle centres: start left (0,1) right (0,-1); goal left/right normal to the goal heading
  for (const s1 of [1, -1]) for (const s3 of [1, -1]) {
    const cx = x - s3 * Math.sin(phi), cy = y + s3 * Math.cos(phi) - s1, D = Math.hypot(cx, cy), th = Math.atan2(cy, cx);
    const w = `${s1 > 0 ? 'L' : 'R'}S${s3 > 0 ? 'L' : 'R'}`;
    if (s1 === s3) tryIt(w, mod(s1 * th), D, mod(s3 * (phi - th)));
    else if (D >= 2 - 1e-12) { const p = Math.sqrt(Math.max(0, D * D - 4)), h = th + s1 * Math.atan2(2, p); tryIt(w, mod(s1 * h), p, mod(s3 * (phi - h))); }
    if (s1 === s3 && D <= 4 + 1e-12) {
      // middle circle on either side of the line of centres; the short middle arc (< pi) is never optimal but is kept out by length
      const al = Math.acos(Math.min(1, D / 4));
      for (const side of [1, -1]) {
        const m1 = th + side * al; // direction from first centre to middle centre
        const h1 = m1 + s1 * (Math.PI / 2); // heading at first tangency
        const mx = 2 * Math.cos(m1), my = 2 * Math.sin(m1), m2 = Math.atan2(cy - my, cx - mx), h2 = m2 - s1 * (Math.PI / 2);
        tryIt(s1 > 0 ? 'LRL' : 'RLR', mod(s1 * h1), mod(-s1 * (h2 - h1)), mod(s1 * (phi - h2)));
      }
    }
  }
  return { segments: best, length: bl * radius, radius };
}

/* Reeds-Shepp. Formula numbers refer to the 1990 paper; phi is the goal heading. */
type Word = [string, number[]];
const polar = (x: number, y: number): [number, number] => [Math.hypot(x, y), Math.atan2(y, x)];
const w2 = wrap;
const EPS = 1e-10;

function tauOmega(u: number, v: number, xi: number, eta: number, phi: number): [number, number] {
  const delta = w2(u - v), A = Math.sin(u) - Math.sin(delta), B = Math.cos(u) - Math.cos(delta) - 1;
  const t1 = Math.atan2(eta * A - xi * B, xi * A + eta * B), t2 = 2 * (Math.cos(delta) - Math.cos(v) - Math.cos(u)) + 3;
  const tau = t2 < 0 ? w2(t1 + Math.PI) : w2(t1);
  return [tau, w2(tau - u + v - phi)];
}

/** Base words starting with a left arc; the symmetries below generate the rest. */
function baseWords(x: number, y: number, phi: number): Word[] {
  const out: Word[] = [];
  const add = (w: string, ...l: number[]): void => { if (l.every(Number.isFinite)) out.push([w, l]); };
  const sp = Math.sin(phi), cp = Math.cos(phi);
  { // 8.1 L+S+L+
    const [u, t] = polar(x - sp, y - 1 + cp), v = w2(phi - t);
    add('LSL', t, u, v);
  }
  { // 8.2 L+S+R+
    const [u1, t1] = polar(x + sp, y - 1 - cp);
    if (u1 * u1 >= 4 - EPS) { const u = Math.sqrt(Math.max(0, u1 * u1 - 4)), t = w2(t1 + Math.atan2(2, u)); add('LSR', t, u, w2(t - phi)); }
  }
  { // 8.3, 8.4 C|C|C and C|CC: the last arc carries its own sign
    const [u1, th] = polar(x - sp, y - 1 + cp);
    if (u1 <= 4 + EPS) { const h = Math.asin(Math.min(1, u1 / 4)), t = w2(th + Math.PI - h); add('LRL', t, -2 * h, w2(phi - t - 2 * h)); }
  }
  { // 8.7, 8.8 CCu|CuC and C|CuCu|C
    const xi = x + sp, eta = y - 1 - cp, rho = (2 + Math.hypot(xi, eta)) / 4;
    if (rho <= 1 + EPS) { const u = Math.acos(Math.min(1, rho)), [t, v] = tauOmega(u, -u, xi, eta, phi); add('LRLR', t, u, -u, v); }
    const r2 = (20 - xi * xi - eta * eta) / 16;
    if (r2 >= -EPS && r2 <= 1 + EPS) { const u = -Math.acos(Math.min(1, Math.max(0, r2))); if (u >= -Math.PI / 2 - EPS) { const [t, v] = tauOmega(u, u, xi, eta, phi); add('LRLR', t, u, u, v); } }
  }
  { // 8.9, 8.10 C|C(pi/2)SC
    { const [rho, th] = polar(x - sp, y - 1 + cp); if (rho >= 2 - EPS) { const r = Math.sqrt(Math.max(0, rho * rho - 4)), u = 2 - r, t = w2(th + Math.atan2(r, -2)), v = w2(phi - Math.PI / 2 - t); add('LRSL', t, -Math.PI / 2, u, v); } }
    { const [rho, th] = polar(-(y - 1 - cp), x + sp); if (rho >= 2 - EPS) { const t = th, u = 2 - rho, v = w2(t + Math.PI / 2 - phi); add('LRSR', t, -Math.PI / 2, u, v); } }
  }
  { // 8.11 C|C(pi/2)SC(pi/2)|C
    const [rho] = polar(x + sp, y - 1 - cp), xi = x + sp, eta = y - 1 - cp;
    if (rho >= 2 - EPS) {
      const u = 4 - Math.sqrt(Math.max(0, rho * rho - 4));
      if (u <= EPS) { const t = w2(Math.atan2((4 - u) * xi - 2 * eta, -2 * xi + (u - 4) * eta)), v = w2(t - phi); add('LRSLR', t, -Math.PI / 2, u, -Math.PI / 2, v); }
    }
  }
  return out;
}

/** Shortest path for a car that can reverse. Every candidate is verified against the goal before it may win. */
export function reedsShepp(a: P2, b: P2, radius = 1): Curve {
  const [x, y, phi] = local(a, b, radius);
  let best: Segment[] = [], bl = Infinity;
  const consider = (w: string, l: number[]): void => {
    let L = 0;
    for (const v of l) L += Math.abs(v);
    if (L >= bl) return;
    let p: P2 = [0, 0, 0];
    const seg = l.map((len, i): Segment => ({ turn: w[i] as Turn, len }));
    for (const s of seg) p = advance(p, s, 1);
    if (Math.abs(p[0] - x) + Math.abs(p[1] - y) > 1e-6 || Math.abs(wrap(p[2] - phi)) > 1e-6) return;
    bl = L; best = seg;
  };
  const swap = (w: string): string => w.replace(/[LR]/g, (c) => (c === 'L' ? 'R' : 'L'));
  const all = (gx: number, gy: number, gp: number, back: boolean): void => {
    for (const flip of [false, true]) for (const refl of [false, true]) {
      // time flip: (-x, y, -phi) with lengths negated; reflection: (x, -y, -phi) with L and R exchanged
      const X = flip ? -gx : gx, Y = refl ? -gy : gy, P = flip !== refl ? -gp : gp;
      for (const [w0, l0] of baseWords(X, Y, P)) {
        let w = refl ? swap(w0) : w0, l = flip ? l0.map((v) => -v) : l0;
        if (back) { w = [...w].reverse().join(''); l = [...l].reverse(); }
        consider(w, l);
      }
    }
  };
  all(x, y, phi, false);
  // backwards: solve from the goal frame and reverse the order of segments
  all(x * Math.cos(phi) + y * Math.sin(phi), x * Math.sin(phi) - y * Math.cos(phi), phi, true);
  return { segments: best.filter((s) => Math.abs(s.len) > 1e-12), length: bl * radius, radius };
}
