# Jointwise

Jointwise is a robotics engine and workbench in strict TypeScript with no runtime dependencies: kinematics, dynamics, motion planning, trajectory optimisation, control and estimation.

[Open the live demo](https://videogameoutlaw.github.io/jointwise/)

![Six plates from the workbench: an arm with all its inverse-kinematics solutions, a planned route round a post, a walking quadruped, a lidar map, a cart-pole swing-up and a parking car](docs/plates.svg)

> Built by Claude Opus 5.5, published as an experiment.

## What is in it

| Area | Contents |
| --- | --- |
| Models | JSON robot description; URDF subset; revolute, prismatic, spherical, floating and fixed joints; closed loops; twelve original robots, plus differential drive and car-with-trailers vehicles |
| Kinematics | Closed-form 6R inverse kinematics (up to eight branches, limits, wrist singularity); damped least squares with joint limits and null-space objectives; Jacobians; manipulability; operational-space inertia |
| Dynamics | RNEA, ABA, CRBA; closed-form derivatives of inverse and forward dynamics; centroidal momentum; held contacts and loops as a KKT system; time stepping with exact friction cones or a Lemke LCP on a polyhedral cone; an energy-conserving discrete-gradient integrator |
| Collision | GJK distance, EPA depth, BVH, conservative-advancement continuous collision, certified joint-space edges and polynomial trajectories |
| Planning | RRT-Connect, RRT*, informed RRT*, PRM*, BIT*; exact Dubins and Reeds-Shepp curves; hybrid A*; state-lattice A*; TOPP-RA; stable sparse RRT; conflict-based search |
| Optimisation | Interior-point QP; sparse ADMM QP with polish; SQP; Hermite-Simpson collocation; iLQR with an augmented Lagrangian; minimum snap and the quadrotor flat map |
| Control | Riccati equations by doubling; LQR and time-varying LQR; condensed MPC; computed torque; impedance; whole-body QP; control-barrier filters; sampled regions of attraction and an interval-arithmetic proof for planar systems |
| Estimation | EKF and UKF on SO(3), SE(2), SE(3); inertial error-state filter; particle filter; IMU preintegration; factor graphs (Gauss-Newton, Levenberg-Marquardt, sparse LDL); incremental smoothing by Givens QR; 2D lidar SLAM; hand-eye and joint-offset calibration |

## How it works

**Dynamics.** Every spatial quantity is expressed in one frame, the world, at the world origin. Motion subspaces and inertias are moved there once, after which the recursions add vectors with no transforms in between. The derivatives follow Singh, Russo and Wensing (2022): each joint column `S` gets `ψ̇ = v_parent × S` and `ψ̈ = a_parent × S + v_parent × ψ̇`, and one backward sweep over composite inertia, force and Coriolis matrices fills both Jacobians. Derivatives are taken in the tangent of the configuration manifold, so quaternions and floating bases need no special case.

**Certified motion.** For each link the engine keeps an upper bound on its distance from every joint above it. A joint displacement `dq` can then move any point of the link at most `Σ |dq_i| · reach_i`. An edge is free when the clearance balls of its samples cover it end to end; a polynomial trajectory is free when, on each sub-interval, Bernstein coefficients of the derivative bound the joint speed tightly enough for the clearance at the midpoint to cover the interval. A "free" verdict therefore covers every instant, not samples, up to floating-point rounding.

**Friction.** A time step solves for contact impulses by projected Gauss-Seidel on the second-order cone. At a fixed point every contact satisfies non-penetration and Coulomb's law with maximum dissipation. The Lemke solver works on the Stewart-Trinkle pyramid and is used to cross-check it.

**Reeds-Shepp.** Base words are generated from the 1990 formulas, expanded by time flip, reflection and reversal. Every candidate is driven forward and compared with the goal before it may win, so a wrong formula cannot produce a wrong path, only a missed one; the tests look for missed ones.

**Conflict-based search.** The high level branches on the first conflict; the low level is space-time A* with the true single-agent distance as its heuristic. The sum of path costs is optimal.

**SLAM.** Point-to-line ICP matches scans; a loop candidate is accepted on inlier fraction and residual; the pose graph is re-solved with Levenberg-Marquardt over a sparse LDL factorisation.

## Run it

Needs Node 22.18 or newer. Python 3 is used by one test as an independent oracle.

```
npm ci
npm run typecheck
npm test
npm run build          # dist/ and site/
npm run serve          # http://127.0.0.1:4173
npm run bench
npm run mutants        # plants bugs and checks that the tests notice
```

Command line, from source or from `dist`:

```
node src/cli/main.ts solve examples/ik6r.json
node src/cli/main.ts plan examples/arm-plan.json
node src/cli/main.ts simulate examples/pendulum-energy.json
node src/cli/main.ts estimate examples/slam.json --compact
echo '{"problem":"id","robot":"pendulum","q":[1.57],"v":[0],"a":[0]}' | node src/cli/main.ts solve -
```

Exit status is 0 when the command ran, 1 when the result says it failed (`"ok": false`, `"status": "infeasible"`, or a value that is not a number), 2 for bad input. Results that are a list of solutions do not set it: `ik6r` with a target out of reach prints `"count": 0` and still exits with 0, so read `count`. [docs/scenes.md](docs/scenes.md) describes every field.

As a library:

```ts
import { compile, CATALOG, rnea, aba, ik6r, defaultArm } from 'jointwise';

const m = compile(CATALOG.arm());
const tau = rnea(m, q, v, a);          // inverse dynamics
const back = aba(m, q, v, tau);        // returns a
const branches = ik6r(defaultArm, pose);
```

## How it is checked

| Claim | Check |
| --- | --- |
| RNEA, ABA, CRBA | Mutual agreement on 120 random trees with every joint type and external forces; a separate Lagrangian oracle in Python (complex-step velocities, fourth-order differences, no spatial algebra) to a relative 2e-8; closed forms for the double pendulum and cart-pole |
| Derivatives | Central differences on the manifold, 40 random trees |
| Conservation | Momentum and energy of a tumbling quadruped; torque-free top against Euler's closed form; discrete-gradient energy drift below 1e-8 J over 500 large steps |
| Inverse kinematics | 500 round trips; branch counts equal to multi-start numerical search |
| GJK and EPA | Exhaustive enumeration of Minkowski-difference faces, to 1e-7 |
| Dubins, Reeds-Shepp | Dense root scan of three-segment paths; 60,000 random and 24,000 structured manoeuvres, none of which may beat the closed form |
| Conflict-based search | Exhaustive joint-space A* on random grids and corridor cases |
| TOPP-RA | Closed-form bang-bang and trapezoid; backward value iteration on a phase grid |
| QP | Enumeration of every active set; KKT residuals; infeasible cases |
| Riccati | Residuals below 1e-7, closed-loop eigenvalues, summed closed-loop cost |
| Filters | NEES and NIS against their degrees of freedom on SE(2), SO(3), SE(3) and the inertial state |
| Preintegration | Step-by-step integration, differenced bias Jacobians, Monte-Carlo covariance |
| Incremental smoothing | Batch Gauss-Newton on the same graph |
| Planned paths | A dense sweep using all shape pairs without the hierarchy; an exact segment test in 2-D |
| Parsers | 4,000 mutated URDF documents and 400 mutated CLI scenes |

The suite has 93 tests. `npm run mutants` plants 36 bugs one at a time; all of them are caught.

## Measured

Intel Xeon E5-1680 v2 (2013), Node 22.23, on a machine busy with other work. Medians from `npm run bench`:

| Operation | Median |
| --- | --- |
| RNEA, arm, 6 dof | 26.6 us |
| ABA, arm, 6 dof | 32.9 us |
| CRBA, arm, 6 dof | 20.9 us |
| forward-dynamics derivatives, arm, 6 dof | 213.3 us |
| RNEA, quadruped, 18 dof | 48.0 us |
| ABA, quadruped, 18 dof | 67.6 us |
| CRBA, quadruped, 18 dof | 37.9 us |
| forward-dynamics derivatives, quadruped, 18 dof | 469.3 us |
| RNEA, random tree, 40 bodies | 126.2 us |
| ABA, random tree, 40 bodies | 172.4 us |
| CRBA, random tree, 40 bodies | 107.3 us |
| forward-dynamics derivatives, random tree, 40 bodies | 1.48 ms |
| analytic 6R IK, all branches | 6.1 us |
| GJK distance, two boxes | 9.4 us |
| GJK + EPA depth, two boxes | 31.1 us |
| Dubins curve | 3.4 us |
| Reeds-Shepp curve | 61.5 us |
| RRT-Connect, 6-dof arm, certified edges (median over seeds) | 55.20 ms |
| TOPP-RA, 500 grid points, 2 joints | 1.03 ms |
| CBS, 5 agents, 8x8 grid | 1.24 ms |
| interior-point QP, 30 variables, 60 inequalities | 3.24 ms |
| continuous Riccati, 8 states | 456.7 us |
| whole-body QP plus contact step, quadruped | 2.55 ms |
| scan match, 180 beams | 754.4 us |

SLAM over 10 noise seeds (190 keyframes each, 1657 ms per run): mean position RMSE 0.184 m with 31.9 closures, 2.135 m from odometry alone.

## Limitations

- The analytic IK covers one family of 6R arms (shoulder and elbow offsets, spherical wrist). Other arms use the numerical solver, which can miss branches.
- Friction is solved iteratively; stacked or badly conditioned contacts converge slowly. Robot contacts are points or spheres against planes; there is no general mesh contact in the simulator.
- Closed loops are constraints with stabilisation, so a small closure error remains during simulation.
- The energy-conserving integrator needs revolute and prismatic joints only.
- The certificates use ordinary floating point with no outward rounding. The planar region-of-attraction proof does round outwards, but relies on the accuracy of the platform's `sin`, and leaves out a small inner ellipse.
- Self-collision skips neighbouring links. Joint-space scenes need one-freedom joints.
- TOPP-RA enforces limits at grid points, not between them. The natural spline through waypoints has no bound on jerk.
- Hybrid A* is not optimal. BIT* and the RRT variants use linear nearest-neighbour search, which is fine for thousands of nodes and not for millions.
- Conflict-based search cannot prove that an instance has no solution; it stops at an expansion limit.
- Collocation and SQP use dense linear algebra and suit problems of a few hundred variables. The nonconvex solvers find local optima.
- The incremental smoother keeps variables in insertion order, so loop closures cause fill until the next refactorisation. It is iSAM-like, not iSAM2.
- SLAM is simulated, and the default loop gate has no protection against perceptual aliasing beyond scan fit.
- The walking controller is tuned for this quadruped on flat ground at low speed.
- URDF meshes, mimic joints and planar joints are not supported.

## Licence

MIT.
