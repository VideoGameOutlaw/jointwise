/** Original robots used by the tests, the CLI and the workbench. */
import type { V3 } from '../math/lie.ts';
import type { Rng } from '../math/rng.ts';
import type { JointSpec, JointType, LinkSpec, RobotSpec } from './model.ts';
import { arm6rSpec } from '../kin/ik6r.ts';

type Inertia = [number, number, number, number, number, number];
/** Thin rod of given length along -z (hanging) with its joint at the top. */
const hanging = (name: string, mass: number, len: number): LinkSpec => {
  const I = (mass * len * len) / 12;
  return { name, mass, com: [0, 0, -len / 2], inertia: [I, I, 1e-4 * mass, 0, 0, 0], shapes: [{ type: 'capsule', radius: 0.02, length: len, xyz: [0, 0, -len / 2] }] };
};

/** Serial pendulum in the x-z plane, point masses at the link tips, so closed forms apply. */
export function pendulum(n: number, len = 1, mass = 1): RobotSpec {
  const links: LinkSpec[] = [{ name: 'base' }], joints: JointSpec[] = [];
  for (let i = 0; i < n; i++) {
    links.push({ name: `l${i + 1}`, mass, com: [0, 0, -len], inertia: [0, 0, 0, 0, 0, 0], shapes: [{ type: 'capsule', radius: 0.02, length: len, xyz: [0, 0, -len / 2] }] });
    joints.push({ name: `j${i + 1}`, type: 'revolute', parent: i ? `l${i}` : 'base', child: `l${i + 1}`, xyz: [0, 0, i ? -len : 0], axis: [0, 1, 0] });
  }
  return { name: `pendulum-${n}`, links, joints, frames: [{ name: 'tip', link: `l${n}`, xyz: [0, 0, -len] }] };
}

/** Cart on a rail along x carrying n hanging poles (n = 1 cart-pole, 2 double, 3 triple). */
export function cartPole(n = 1, mc = 1, mp = 0.2, len = 0.6): RobotSpec {
  const links: LinkSpec[] = [{ name: 'rail' }, { name: 'cart', mass: mc, inertia: [0.01, 0.01, 0.01, 0, 0, 0], shapes: [{ type: 'box', size: [0.3, 0.2, 0.15] }] }];
  const joints: JointSpec[] = [{ name: 'slide', type: 'prismatic', parent: 'rail', child: 'cart', axis: [1, 0, 0], lower: -2.4, upper: 2.4, effort: 20 }];
  for (let i = 0; i < n; i++) {
    links.push({ name: `pole${i + 1}`, mass: mp, com: [0, 0, -len], inertia: [0, 0, 0, 0, 0, 0] });
    joints.push({ name: `hinge${i + 1}`, type: 'revolute', parent: i ? `pole${i}` : 'cart', child: `pole${i + 1}`, xyz: [0, 0, i ? -len : 0], axis: [0, -1, 0], effort: 0 });
  }
  return { name: `cart-pole-${n}`, links, joints };
}

/** One-legged hopper confined to the sagittal plane. */
export function hopper(): RobotSpec {
  return {
    name: 'hopper',
    links: [
      { name: 'world' }, { name: 'slideX', mass: 0.01, inertia: [1e-5, 1e-5, 1e-5, 0, 0, 0] },
      { name: 'body', mass: 4, inertia: [0.03, 0.03, 0.03, 0, 0, 0], shapes: [{ type: 'box', size: [0.2, 0.2, 0.12] }] },
      hanging('thigh', 0.6, 0.3), hanging('shank', 0.3, 0.3),
    ],
    joints: [
      { name: 'x', type: 'prismatic', parent: 'world', child: 'slideX', axis: [1, 0, 0] },
      { name: 'z', type: 'prismatic', parent: 'slideX', child: 'body', axis: [0, 0, 1] },
      { name: 'hip', type: 'revolute', parent: 'body', child: 'thigh', axis: [0, 1, 0], effort: 60 },
      { name: 'knee', type: 'revolute', parent: 'thigh', child: 'shank', xyz: [0, 0, -0.3], axis: [0, 1, 0], effort: 60 },
    ],
    frames: [{ name: 'foot', link: 'shank', xyz: [0, 0, -0.3] }],
  };
}

export const LEGS = ['lf', 'rf', 'lh', 'rh'] as const;
/** Twelve-joint quadruped with a floating trunk. */
export function quadruped(): RobotSpec {
  const links: LinkSpec[] = [{ name: 'trunk', mass: 12, inertia: [0.08, 0.28, 0.32, 0, 0, 0], shapes: [{ type: 'box', size: [0.5, 0.2, 0.12] }] }];
  const joints: JointSpec[] = [], frames: RobotSpec['frames'] = [];
  LEGS.forEach((l) => {
    const sx = l[1] === 'f' ? 1 : -1, sy = l[0] === 'l' ? 1 : -1;
    links.push({ name: `${l}-hip`, mass: 0.7, com: [0, sy * 0.03, 0], inertia: [0.0008, 0.0008, 0.0008, 0, 0, 0] });
    links.push(hanging(`${l}-thigh`, 0.9, 0.22), hanging(`${l}-shank`, 0.25, 0.22));
    joints.push({ name: `${l}-abd`, type: 'revolute', parent: 'trunk', child: `${l}-hip`, xyz: [sx * 0.22, sy * 0.1, 0], axis: [1, 0, 0], lower: -0.9, upper: 0.9, effort: 40 });
    joints.push({ name: `${l}-swing`, type: 'revolute', parent: `${l}-hip`, child: `${l}-thigh`, xyz: [0, sy * 0.07, 0], axis: [0, 1, 0], lower: -1.2, upper: 2.6, effort: 40 });
    joints.push({ name: `${l}-knee`, type: 'revolute', parent: `${l}-thigh`, child: `${l}-shank`, xyz: [0, 0, -0.22], axis: [0, 1, 0], lower: -2.7, upper: -0.1, effort: 40 });
    frames.push({ name: `${l}-foot`, link: `${l}-shank`, xyz: [0, 0, -0.22] });
  });
  return { name: 'quadruped', base: 'floating', links, joints, frames };
}

/** Two two-joint fingers on a palm, in the horizontal plane. */
export function planarHand(): RobotSpec {
  const links: LinkSpec[] = [{ name: 'palm', shapes: [{ type: 'box', size: [0.05, 0.2, 0.04] }] }], joints: JointSpec[] = [], frames: RobotSpec['frames'] = [];
  for (const [n, s] of [['a', 1], ['b', -1]] as const) {
    for (const k of [1, 2]) links.push({ name: `${n}${k}`, mass: 0.08, com: [0.04, 0, 0], inertia: [1e-5, 6e-5, 6e-5, 0, 0, 0], shapes: [{ type: 'capsule', radius: 0.008, length: 0.08, xyz: [0.04, 0, 0], rpy: [0, Math.PI / 2, 0] }] });
    joints.push({ name: `${n}-mcp`, type: 'revolute', parent: 'palm', child: `${n}1`, xyz: [0.02, s * 0.05, 0], axis: [0, 0, 1], lower: -1.6, upper: 1.6, effort: 2 });
    joints.push({ name: `${n}-pip`, type: 'revolute', parent: `${n}1`, child: `${n}2`, xyz: [0.08, 0, 0], axis: [0, 0, 1], lower: -2, upper: 2, effort: 2 });
    frames.push({ name: `${n}-tip`, link: `${n}2`, xyz: [0.08, 0, 0] });
  }
  return { name: 'planar-hand', gravity: [0, 0, 0], links, joints, frames };
}

/** Free-flying quadrotor body (thrusts are applied as a body wrench). */
export function quadrotor(): RobotSpec {
  return { name: 'quadrotor', base: 'floating', links: [{ name: 'frame', mass: 0.8, inertia: [0.006, 0.006, 0.011, 0, 0, 0], shapes: [{ type: 'box', size: [0.3, 0.3, 0.06] }] }], joints: [] };
}
/** Ball-joint arm: spherical shoulder, revolute elbow. */
export function ballArm(): RobotSpec {
  return {
    name: 'ball-arm', links: [{ name: 'base' }, hanging('upper', 2, 0.4), hanging('fore', 1, 0.35)],
    joints: [{ name: 'shoulder', type: 'spherical', parent: 'base', child: 'upper' }, { name: 'elbow', type: 'revolute', parent: 'upper', child: 'fore', xyz: [0, 0, -0.4], axis: [0, 1, 0] }],
    frames: [{ name: 'tip', link: 'fore', xyz: [0, 0, -0.35] }],
  };
}
/** Planar four-bar linkage: a chain of three bars closed by a loop constraint. */
export function fourBar(): RobotSpec {
  const bar = (name: string, len: number): LinkSpec => ({ name, mass: len, com: [len / 2, 0, 0], inertia: [1e-3, (len ** 3) / 12, (len ** 3) / 12, 0, 0, 0] });
  return {
    name: 'four-bar', links: [{ name: 'ground' }, bar('crank', 0.3), bar('coupler', 0.8), bar('rocker', 0.6)],
    joints: [
      { name: 'a', type: 'revolute', parent: 'ground', child: 'crank', axis: [0, -1, 0] },
      { name: 'b', type: 'revolute', parent: 'crank', child: 'coupler', xyz: [0.3, 0, 0], axis: [0, -1, 0] },
      { name: 'd', type: 'revolute', parent: 'ground', child: 'rocker', xyz: [0.7, 0, 0], axis: [0, -1, 0] },
    ],
    loops: [{ name: 'c', linkA: 'coupler', pointA: [0.8, 0, 0], linkB: 'rocker', pointB: [0.6, 0, 0] }],
  };
}

export const CATALOG: Record<string, () => RobotSpec> = {
  arm: () => arm6rSpec(), pendulum: () => pendulum(1), 'double-pendulum': () => pendulum(2), 'cart-pole': () => cartPole(1), 'double-cart-pole': () => cartPole(2), 'triple-cart-pole': () => cartPole(3),
  hopper, quadruped, 'planar-hand': planarHand, quadrotor, 'ball-arm': ballArm, 'four-bar': fourBar,
};

/** Random tree for property tests. */
export function randomTree(rng: Rng, n: number, types: JointType[] = ['revolute', 'prismatic', 'spherical', 'fixed'], base: 'fixed' | 'floating' = 'fixed'): RobotSpec {
  const v = (s: number): V3 => [rng.range(-s, s), rng.range(-s, s), rng.range(-s, s)];
  const link = (name: string): LinkSpec => {
    const a = rng.range(0.02, 0.1), b = rng.range(0.02, 0.1), c = rng.range(0.02, 0.1), x = rng.range(-0.005, 0.005), y = rng.range(-0.005, 0.005), z = rng.range(-0.005, 0.005);
    return { name, mass: rng.range(0.3, 3), com: v(0.3), inertia: [b + c, a + c, a + b, x, y, z] as Inertia };
  };
  const links = [link('b0')], joints: JointSpec[] = [];
  for (let i = 1; i <= n; i++) {
    links.push(link(`b${i}`));
    let axis = v(1);
    while (Math.hypot(...axis) < 0.1) axis = v(1);
    joints.push({ name: `j${i}`, type: types[rng.int(types.length)], parent: `b${rng.int(i)}`, child: `b${i}`, xyz: v(0.5), rpy: v(3), axis });
  }
  return { name: 'random', base, links, joints };
}
