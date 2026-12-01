/** Riccati equations by structure-preserving doubling, LQR gains, and time-varying LQR. */
import { Mat, LU, inverse } from '../math/linalg.ts';

/** Doubling iteration shared by both equations. Quadratic convergence. */
function doubling(A0: Mat, G0: Mat, H0: Mat): { X: Mat; iterations: number } {
  const n = A0.r, I = Mat.eye(n);
  let A = A0, G = G0, H = H0;
  for (let k = 1; k <= 60; k++) {
    const W = new LU(I.plus(G.mul(H))), WiA = W.solveMat(A), WiG = W.solveMat(G);
    const H1 = H.plus(A.T.mul(H).mul(WiA)).sym(), G1 = G.plus(A.mul(WiG).mul(A.T)).sym(), d = H1.minus(H).maxAbs();
    A = A.mul(WiA); G = G1; H = H1;
    if (!Number.isFinite(d)) throw new Error('Riccati doubling diverged: the pair is not stabilisable');
    if (d <= 1e-14 * H.maxAbs()) return { X: H, iterations: k };
  }
  throw new Error('Riccati doubling did not converge: the pair may not be stabilisable');
}
/** Discrete algebraic Riccati equation X = AᵀXA − AᵀXB(R + BᵀXB)⁻¹BᵀXA + Q. */
export function dare(A: Mat, B: Mat, Q: Mat, R: Mat): Mat { return doubling(A, B.mul(inverse(R)).mul(B.T).sym(), Q).X; }
/** Continuous algebraic Riccati equation AᵀX + XA − XBR⁻¹BᵀX + Q = 0, through a Cayley transform. */
export function care(A: Mat, B: Mat, Q: Mat, R: Mat): Mat {
  const n = A.r, I = Mat.eye(n), G = B.mul(inverse(R)).mul(B.T).sym(), g = 1 + A.maxAbs(), Ag = A.plus(I, -g), Agi = inverse(Ag);
  const W = inverse(Ag.T.plus(Q.mul(Agi).mul(G)));
  return doubling(I.plus(W.T, 2 * g), Agi.mul(G).mul(W).scale(2 * g).sym(), W.mul(Q).mul(Agi).scale(2 * g).sym()).X;
}
export function lqrContinuous(A: Mat, B: Mat, Q: Mat, R: Mat): { K: Mat; P: Mat } { const P = care(A, B, Q, R); return { P, K: inverse(R).mul(B.T).mul(P) }; }
export function lqrDiscrete(A: Mat, B: Mat, Q: Mat, R: Mat): { K: Mat; P: Mat } {
  const P = dare(A, B, Q, R), BtP = B.T.mul(P);
  return { P, K: new LU(R.plus(BtP.mul(B))).solveMat(BtP.mul(A)) };
}
/** Finite-horizon time-varying LQR for a discrete linearisation. */
export function tvlqr(As: Mat[], Bs: Mat[], Q: Mat, R: Mat, Qf: Mat): { K: Mat[]; P: Mat[] } {
  const N = As.length, K = new Array<Mat>(N), P = new Array<Mat>(N + 1);
  P[N] = Qf;
  for (let k = N - 1; k >= 0; k--) {
    const BtP = Bs[k].T.mul(P[k + 1]);
    K[k] = new LU(R.plus(BtP.mul(Bs[k]))).solveMat(BtP.mul(As[k]));
    P[k] = Q.plus(As[k].T.mul(P[k + 1]).mul(As[k].minus(Bs[k].mul(K[k])))).sym();
  }
  return { K, P };
}
export function careResidual(A: Mat, B: Mat, Q: Mat, R: Mat, X: Mat): number { return A.T.mul(X).plus(X.mul(A)).minus(X.mul(B).mul(inverse(R)).mul(B.T).mul(X)).plus(Q).maxAbs() / (1 + X.maxAbs()); }
export function dareResidual(A: Mat, B: Mat, Q: Mat, R: Mat, X: Mat): number {
  const AX = A.T.mul(X), S = inverse(R.plus(B.T.mul(X).mul(B)));
  return AX.mul(A).minus(X).minus(AX.mul(B).mul(S).mul(B.T.mul(X).mul(A))).plus(Q).maxAbs() / (1 + X.maxAbs());
}
