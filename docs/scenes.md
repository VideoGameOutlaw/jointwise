# Scene files

Every command reads one JSON object. Angles are radians, lengths metres. Where a robot is needed, give `"robot"` (a name from `jointwise robots`, or an inline description) or `"urdf"` (URDF text). Configurations `q` list joints in tree order; a spherical joint takes `[w, x, y, z]`, a floating base `[x, y, z, qw, qx, qy, qz]`. Velocities use the body frame for those joints.

## solve

| `problem` | fields | result |
| --- | --- | --- |
| `fk` | `robot`, `q`, `frame` | `xyz`, `quat` |
| `jacobian` | `robot`, `q`, `frame` | 6 x n `J` (rows angular then linear, world axes), `manipulability`, `condition` |
| `ik6r` | `target` `{xyz, rpy}`, optional `geometry`, `limits` | every closed-form branch |
| `ik` | `robot`, `frame`, `target`, optional `q`, `positionOnly`, `all`, `restarts` | damped least squares |
| `id` / `fd` | `robot`, `q`, `v`, `a` or `tau` | `tau` or `a` |
| `mass` | `robot`, `q` | `M`, `gravity` |
| `qp` | `P`, `q`, optional `A`, `b`, `G`, `h` | minimise ½xᵀPx + qᵀx with Ax = b, Gx <= h |
| `lqr` | `A`, `B`, `Q`, `R`, optional `discrete` | `K`, `P` |
| `curve` | `kind` (`dubins`, `reeds-shepp`), `from`, `to`, `radius`, optional `step` | exact shortest curve |

## plan

- `arm`: `robot`, `start`, `goal`, `obstacles`, `planner` (`rrt-connect`, `rrt-star`, `informed-rrt-star`, `prm-star`, `bit-star`), `seed`, `iterations`, `margin`, `shortcut`, `self`, and `time: true` for a TOPP-RA timing with a continuous collision certificate. Obstacles have `type` `box` (`size`), `sphere` (`radius`), `capsule` or `cylinder` (`radius`, `length`), or `hull` (`points`), with `xyz` and `rpy`.
- `car`: `width`, `height`, `start`, `goal`, `radius`, `length`, `boxes` as `[x0, y0, x1, y1]`.
- `mapf`: `map` (strings, `#` is blocked), `starts`, `goals` as `[column, row]`.
- `minsnap`: `points`, and `times` or `duration`.

## simulate

`robot`, `q`, `v`, `tau` (constant), `dt`, `duration`, `sample`, `integrator` (`rk4`, `symplectic`, `energy`, `contact`, `held`), `contacts` `[{link, point, radius}]`, `ground`, `mu`. Or `problem: "walk"` with `gait` and `speed` for the quadruped under whole-body control.

## estimate

- `posegraph`: `poses` `[[x, y, theta]]`, `edges` `[{between: [i, j], z, sd, robust}]`. Pose 0 is fixed.
- `slam`: the built-in lidar loop; `seed`, `laps`, `noise`, `closeLoops`, `matchOdometry`.
- `handeye`: lists `A` and `B` of motions `{xyz, rpy}` with A X = X B.

## Robot descriptions

`jointwise robots <name>` prints a complete example. Joints are `fixed`, `revolute`, `prismatic`, `spherical` or `floating`; `base` is `fixed` or `floating`; `loops` join two points on two links.
