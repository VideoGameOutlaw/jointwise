import test from 'node:test';
import assert from 'node:assert/strict';
import { type Pose, type V3, add3, cross, dot3, expSO3, mul3, norm3, papply, sub3 } from '../src/math/lie.ts';
import { Rng } from '../src/math/rng.ts';
import { compile } from '../src/model/model.ts';
import { arm6rSpec } from '../src/kin/ik6r.ts';
import { aabb, at, pointDistance, proximity, support, timeOfImpact, type Convex, type Motion } from '../src/plan/gjk.ts';
import { BVH, boxGap, Scene, type Obstacle } from '../src/plan/scene.ts';
import { Spline } from '../src/plan/toppra.ts';
import { certify, evalPoly, speedBound } from '../src/opt/certify.ts';
import { close, near } from './util.ts';

const rng = new Rng(31);
const pose = (s: number): Pose => ({ R: expSO3(rng.vec(3, 3)), p: rng.vec(3, s) as V3 });
const hull = (n: number): Convex => ({ kind: 'hull', r: 0, pts: Array.from({ length: n }, () => rng.vec(3, 0.5) as V3) });
const box = (): Convex => ({ kind: 'box', r: 0, h: [rng.range(0.1, 0.5), rng.range(0.1, 0.5), rng.range(0.1, 0.5)] });
const verts = (s: Convex, T: Pose): V3[] => {
  if (s.kind === 'hull') return s.pts.map((p) => papply(T, p));
  if (s.kind !== 'box') throw new Error('x');
  return [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z) => papply(T, [x * s.h[0], y * s.h[1], z * s.h[2]]))));
};
function pointTriangle(a: V3, b: V3, c: V3): number {
  const seg = (p: V3, q: V3): number => { const d = sub3(q, p), t = Math.min(1, Math.max(0, -dot3(p, d) / (dot3(d, d) || 1))); return norm3(add3(p, mul3(d, t))); };
  const n = cross(sub3(b, a), sub3(c, a)), nn = dot3(n, n);
  if (nn > 1e-20) {
    const inside = [[a, b], [b, c], [c, a]].every(([p, q]) => dot3(cross(sub3(q, p), mul3(p, -1)), n) >= 0);
    if (inside) return Math.abs(dot3(a, n)) / Math.sqrt(nn);
  }
  return Math.min(seg(a, b), seg(b, c), seg(c, a));
}
/** Every supporting triangle of the Minkowski difference, by enumeration. */
function brute(A: V3[], B: V3[]): number {
  const M = A.flatMap((a) => B.map((b) => sub3(a, b)));
  let dist = Infinity, depth = Infinity, inside = true;
  for (let i = 0; i < M.length; i++) for (let j = i + 1; j < M.length; j++) for (let k = j + 1; k < M.length; k++) {
    const n = cross(sub3(M[j], M[i]), sub3(M[k], M[i])), l = norm3(n);
    if (l < 1e-10) continue;
    let u = mul3(n, 1 / l), d = dot3(u, M[i]), pos = false, neg = false;
    for (const p of M) { const x = dot3(u, p) - d; if (x > 1e-10) pos = true; else if (x < -1e-10) neg = true; if (pos && neg) break; }
    if (pos && neg) continue;
    if (pos) { u = mul3(u, -1); d = -d; }
    if (d < 0) inside = false;
    depth = Math.min(depth, d);
    dist = Math.min(dist, pointTriangle(M[i], M[j], M[k]));
  }
  return inside ? -depth : dist;
}

test('GJK and EPA against exhaustive Minkowski face enumeration (boxes and hulls)', () => {
  let pen = 0, sep = 0;
  for (let t = 0; t < 120; t++) {
    const A = t % 2 ? hull(5) : hull(6), B = t % 3 ? hull(5) : hull(4), TA = pose(0.5), TB = pose(0.5);
    const d = proximity(A, TA, B, TB).d, e = brute(verts(A, TA), verts(B, TB));
    close(d, e, 1e-7, `case ${t}`);
    if (e < 0) pen++; else sep++;
  }
  for (let t = 0; t < 6; t++) { const A = box(), B = box(), TA = pose(0.4), TB = pose(0.4); close(proximity(A, TA, B, TB).d, brute(verts(A, TA), verts(B, TB)), 1e-7, 'boxes'); }
  assert.ok(pen > 20 && sep > 20, `${pen} penetrating, ${sep} separated`);
});

test('closed forms: spheres, capsules, box faces, witnesses and normals', () => {
  const I = (p: V3): Pose => ({ R: [1, 0, 0, 0, 1, 0, 0, 0, 1], p });
  close(proximity({ kind: 'point', r: 0.3 }, I([0, 0, 0]), { kind: 'point', r: 0.4 }, I([1, 2, 2])).d, 3 - 0.7, 1e-12);
  close(proximity({ kind: 'point', r: 0.3 }, I([0, 0, 0]), { kind: 'point', r: 0.4 }, I([0.1, 0, 0])).d, 0.1 - 0.7, 1e-12);
  close(proximity({ kind: 'segment', half: 1, r: 0.1 }, I([0, 0, 0]), { kind: 'segment', half: 1, r: 0.2 }, { R: expSO3([Math.PI / 2, 0, 0]), p: [0.5, 0, 0] }).d, 0.2, 1e-10);
  // crossing segments: a flat Minkowski sum, depth equals the radii
  close(proximity({ kind: 'segment', half: 1, r: 0.1 }, I([0, 0, 0]), { kind: 'segment', half: 1, r: 0.2 }, { R: expSO3([Math.PI / 2, 0, 0]), p: [0, 0, 0] }).d, -0.3, 1e-9);
  const b: Convex = { kind: 'box', h: [1, 1, 1], r: 0 };
  close(pointDistance(b, I([0, 0, 0]), [0, 0, 0.75]), -0.25, 1e-9);
  close(pointDistance(b, I([0, 0, 0]), [2, 2, 2]), Math.sqrt(3), 1e-9);
  close(proximity({ kind: 'cylinder', radius: 0.5, half: 1, r: 0 }, I([0, 0, 0]), b, I([2, 0, 0])).d, 0.5, 1e-7);
  for (let t = 0; t < 100; t++) {
    const A: Convex = { kind: 'cylinder', radius: 0.3, half: 0.4, r: 0.02 }, B = box(), TA = pose(0.6), TB = pose(0.6), p = proximity(A, TA, B, TB);
    if (p.d > 1e-3) { close(norm3(sub3(p.pa, p.pb)), p.d, 1e-6); near(mul3(sub3(p.pa, p.pb), 1 / p.d), p.n, 1e-4); }
    // translating A along the normal by -d puts the pair in touching contact
    if (p.d < -1e-3) close(proximity(A, { R: TA.R, p: add3(TA.p, mul3(p.n, -p.d)) }, B, TB).d, 0, 2e-4, 'depth resolves');
  }
});

test('continuous collision: time of impact is never late and is tight', () => {
  let hits = 0;
  for (let t = 0; t < 60; t++) {
    const A = box(), B = hull(8), MA: Motion = { T: { R: expSO3(rng.vec(3)), p: [-2, 0, 0] }, v: [4, rng.range(-0.6, 0.6), rng.range(-0.6, 0.6)], w: rng.vec(3, 2) as V3 }, MB: Motion = { T: pose(0.2), v: [0, 0, 0], w: rng.vec(3, 1) as V3 };
    const toi = timeOfImpact(A, MA, B, MB);
    let first: number | null = null;
    for (let k = 0; k <= 1500 && first === null; k++) if (proximity(A, at(MA, k / 1500), B, at(MB, k / 1500)).d <= 0) first = k / 1500;
    if (first === null) { if (toi !== null) assert.ok(proximity(A, at(MA, toi), B, at(MB, toi)).d < 1e-5); continue; }
    hits++;
    assert.ok(toi !== null && toi <= first + 1e-9 && first - toi < 1 / 1500 + 2e-3, `toi ${toi} vs dense ${first}`);
  }
  assert.ok(hits > 20);
  // pure rotation: a long bar swings into a peg, angle known from geometry
  const bar: Convex = { kind: 'segment', half: 1, r: 0.05 }, spin = timeOfImpact(bar, { T: { R: expSO3([0, Math.PI / 2, 0]), p: [0, 0, 0] }, v: [0, 0, 0], w: [0, 0, 1.5] }, { kind: 'point', r: 0.05 }, { T: { R: expSO3([0, 0, 0]), p: [0, 0.8, 0] }, v: [0, 0, 0], w: [0, 0, 0] });
  assert.ok(spin !== null); close(spin * 1.5, Math.PI / 2 - Math.asin(0.1 / 0.8), 1e-5);
  // a thin plate that discrete sampling would tunnel through
  const plate: Convex = { kind: 'box', h: [1e-4, 1, 1], r: 0 }, bullet: Convex = { kind: 'point', r: 1e-3 };
  const toi = timeOfImpact(bullet, { T: { R: expSO3([0, 0, 0]), p: [-1, 0, 0] }, v: [2, 0, 0], w: [0, 0, 0] }, plate, { T: { R: expSO3([0, 0, 0]), p: [0, 0, 0] }, v: [0, 0, 0], w: [0, 0, 0] });
  assert.ok(toi !== null); close(toi, (1 - 1.1e-3) / 2, 1e-5);
});

test('AABBs contain their shapes and the BVH returns the brute-force nearest set', () => {
  const boxes = Array.from({ length: 60 }, () => aabb(box(), pose(5))), bvh = new BVH(boxes);
  for (let t = 0; t < 50; t++) {
    const q = aabb(box(), pose(5)), got = new Set<number>();
    bvh.query(q, () => 1, (i) => { got.add(i); });
    boxes.forEach((b, i) => assert.equal(got.has(i), boxGap(b, q) <= 1));
  }
  const s: Convex = { kind: 'cylinder', radius: 0.3, half: 0.5, r: 0.1 }, T = pose(1), B = aabb(s, T);
  for (let t = 0; t < 200; t++) { const d = rng.gauss(3) as V3, p = add3(support(s, T, d), mul3(d, s.r / norm3(d))); for (let k = 0; k < 3; k++) assert.ok(p[k] <= B.hi[k] + 1e-12 && p[k] >= B.lo[k] - 1e-12); }
});

const arm = compile(arm6rSpec());
const obstacles: Obstacle[] = Array.from({ length: 12 }, () => ({ shape: box(), pose: { R: expSO3(rng.vec(3)), p: [rng.range(0.4, 1), rng.range(-1, 1), rng.range(0, 1.2)] as V3 } }));
test('scene clearance through the BVH equals brute force', () => {
  const sc = new Scene(arm, obstacles);
  for (let t = 0; t < 60; t++) { const q = rng.vec(6, 2); close(sc.clearance(q), sc.clearanceBrute(q), 1e-9); assert.equal(sc.free(q), sc.clearanceBrute(q) > 0); }
});

test('certified edges: no edge reported free contains a collision in a dense sweep', () => {
  const sc = new Scene(arm, obstacles.slice(0, 4).map((o) => ({ ...o, shape: { kind: 'box', h: [0.08, 0.08, 0.08], r: 0 } as Convex })));
  let free = 0, blocked = 0;
  for (let t = 0; t < 150; t++) {
    const a = rng.vec(6, 1.2), b = a.map((x) => x + rng.range(-0.5, 0.5)), ok = sc.edgeFree(a, b);
    let dense = Infinity;
    for (let k = 0; k <= 200; k++) dense = Math.min(dense, sc.clearanceBrute(a.map((x, i) => x + (k / 200) * (b[i] - x))));
    if (ok) { free++; assert.ok(dense > 0); } else { blocked++; assert.ok(dense < 2e-3, `refused an edge with clearance ${dense}`); }
  }
  assert.ok(free > 20 && blocked > 10, `${free} free ${blocked} blocked`);
});

test('trajectory certificate: Bernstein speed bounds hold and the verdict matches dense sampling', () => {
  for (let t = 0; t < 100; t++) {
    const c = rng.vec(6, 2), a = rng.range(0, 1), b = a + rng.range(0.01, 1), bound = speedBound(c, a, b);
    let m = 0;
    for (let k = 0; k <= 200; k++) { const x = a + ((b - a) * k) / 200; m = Math.max(m, Math.abs((evalPoly(c, x + 1e-6) - evalPoly(c, x - 1e-6)) / 2e-6)); }
    assert.ok(bound >= m - 1e-6);
  }
  const sc = new Scene(arm, [{ shape: { kind: 'point', r: 0.15 }, pose: { R: expSO3([0, 0, 0]), p: [0.7, 0, 0.7] } }]);
  const far = new Spline([[0.9, -0.9, 1.2, 0, 0.3, 0], [1.4, -0.7, 1.0, 0, 0.5, 0.2], [2, -0.8, 1.3, 0, 0.3, 0]]), hit = new Spline([[0.9, -0.6, 0.5, 0, 0.3, 0], [-0.9, -0.6, 0.5, 0, 0.3, 0]]);
  const c1 = certify(sc, far.pieces()), c2 = certify(sc, hit.pieces());
  assert.ok(c1.ok && c1.checks > 1 && !c2.ok);
  for (let k = 0; k <= 500; k++) assert.ok(sc.clearanceBrute(far.at((far.length * k) / 500).q) > 0);
});
