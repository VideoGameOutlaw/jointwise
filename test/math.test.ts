import test from 'node:test';
import assert from 'node:assert/strict';
import { Mat, LU, cholesky, cholSolve, eigSym, eigenvalues, expm, inverse, pinv, spdInverse, svd } from '../src/math/linalg.ts';
import { SymBuilder, SparseLDL } from '../src/math/sparse.ts';
import { Rng } from '../src/math/rng.ts';
import { expSE3, expSO3, JlInvSO3, JlSO3, JrInvSO3, JrSO3, logSE3, logSO3, mul2, inv2, pinvert, pmul, quatFromR, r3mat, rFromQuat, rmul, wrap } from '../src/math/lie.ts';
import { close, near, nearMat } from './util.ts';

const R = new Rng(7);
const rand = (r: number, c: number): Mat => new Mat(r, c, R.vec(r * c));

test('LU, Cholesky, inverse, pseudo-inverse on random matrices', () => {
  for (let n = 1; n <= 12; n++) {
    const A = rand(n, n), x = R.vec(n);
    near(new LU(A).solve(A.mulv(x)), x, 1e-8);
    const S = A.mul(A.T).plus(Mat.eye(n, 0.1)), L = cholesky(S);
    assert.ok(L);
    near(cholSolve(L, S.mulv(x)), x, 1e-8);
    nearMat(S.mul(spdInverse(S)), Mat.eye(n), 1e-9);
    nearMat(inverse(S).mul(S), Mat.eye(n), 1e-9);
  }
  const B = rand(4, 7), P = pinv(B);
  nearMat(B.mul(P).mul(B), B, 1e-12);
  nearMat(P.mul(B).mul(P), P, 1e-12);
  assert.equal(cholesky(Mat.rows([[1, 2], [2, 1]])), null);
  assert.throws(() => new LU(new Mat(2, 2)));
});

test('symmetric eigen, SVD and general eigenvalues reconstruct', () => {
  for (let n = 2; n <= 9; n++) {
    const S = rand(n, n).sym(), { w, V } = eigSym(S);
    nearMat(V.mul(Mat.diag(w)).mul(V.T), S, 1e-11);
    const A = rand(n + 2, n), d = svd(A);
    nearMat(d.U.mul(Mat.diag(d.s)).mul(d.V.T), A, 1e-11);
    const G = rand(n, n), ev = eigenvalues(G);
    assert.equal(ev.length, n);
    let tr = 0;
    for (let i = 0; i < n; i++) tr += G.at(i, i);
    close(ev.reduce((s, e) => s + e.re, 0), tr, 1e-9, 'trace');
    // product of eigenvalues equals the determinant
    let re = 1, im = 0;
    for (const e of ev) { const t = re * e.re - im * e.im; im = re * e.im + im * e.re; re = t; }
    close(re, new LU(G).det(), 1e-8, 'det'); close(im, 0, 1e-8);
    // each eigenvalue annihilates (A - aI)² + b²I
    for (const e of ev) { const K = G.minus(Mat.eye(n, e.re)), M = K.mul(K).plus(Mat.eye(n, e.im ** 2)); close(svd(M).s[n - 1], 0, 1e-7, 'eigen residual'); }
  }
  const e = expm(Mat.rows([[0, -1], [1, 0]]));
  near(e.d, [Math.cos(1), -Math.sin(1), Math.sin(1), Math.cos(1)], 1e-13);
});

test('sparse LDL agrees with dense solves and reports definiteness', () => {
  for (let t = 0; t < 30; t++) {
    const n = 3 + R.int(30), b = new SymBuilder(n), D = new Mat(n, n);
    const put = (i: number, j: number, v: number): void => { b.add(i, j, v); D.add(i, j, v); if (i !== j) D.add(j, i, v); };
    for (let i = 0; i < n; i++) put(i, i, 8 + R.next());
    for (let k = 0; k < 2 * n; k++) { const i = R.int(n), j = R.int(n); if (i !== j) put(i, j, R.range(-1, 1)); }
    const x = R.vec(n), f = new SparseLDL(b);
    near(f.solve(D.mulv(x)), x, 1e-9);
    close(f.logDet(), Math.log(Math.abs(new LU(D).det())), 1e-8);
    assert.equal(f.positive, cholesky(D) !== null);
  }
});

test('SO(3) and SE(3): exponential, logarithm, Jacobians, quaternions', () => {
  for (let t = 0; t < 200; t++) {
    const w = R.vec(3, 1.8), Rm = expSO3(w);
    near(logSO3(Rm), w, 1e-9);
    near(rFromQuat(quatFromR(Rm)), Rm, 1e-12);
    const x = [...w, ...R.vec(3, 3)];
    near(logSE3(expSE3(x)), x, 1e-9);
    near(r3mat(JlSO3(w)).mul(r3mat(JlInvSO3(w))).d, Mat.eye(3).d, 1e-9);
    near(r3mat(JrSO3(w)).mul(r3mat(JrInvSO3(w))).d, Mat.eye(3).d, 1e-9);
    const d = R.vec(3, 1e-6);
    near(expSO3([w[0] + d[0], w[1] + d[1], w[2] + d[2]]), rmul(expSO3(r3mat(JlSO3(w)).mulv(d)), Rm), 1e-11);
    const T = expSE3(x), I = pmul(T, pinvert(T));
    near(I.p, [0, 0, 0], 1e-12);
  }
  for (const a of [0, 1e-9, 1e-4, 3.14159, Math.PI - 1e-9]) near(logSO3(expSO3([a, 0, 0])).map(Math.abs), [a, 0, 0], 1e-7);
  const a: [number, number, number] = [1, 2, 2.5];
  near(mul2(a, inv2(a)), [0, 0, 0], 1e-12);
  assert.ok(wrap(Math.PI) < Math.PI && wrap(-Math.PI) >= -Math.PI);
});
