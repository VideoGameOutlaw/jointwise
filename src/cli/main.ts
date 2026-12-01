#!/usr/bin/env node
import { readFileSync, realpathSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { CATALOG } from '../model/robots.ts';
import { ModelError } from '../model/model.ts';
import { estimateCmd, planCmd, simulateCmd, solveCmd, UsageError } from './commands.ts';

const HELP = `jointwise <command> <scene.json | -> [--compact]

  solve      fk, jacobian, ik, ik6r, id, fd, mass, qp, lqr, curve
  plan       arm, car, mapf, minsnap
  simulate   any robot (rk4, symplectic, energy, contact, held), or "walk"
  estimate   posegraph, slam, handeye
  robots     list the built-in robots; "robots <name>" prints a description

Scenes are JSON objects; see docs/scenes.md and examples/. Use - to read standard input.
Exit status: 0 success, 1 the problem has no solution or failed, 2 bad input.
`;

export function run(argv: string[], read: (path: string) => string, out: (s: string) => void, err: (s: string) => void): number {
  const compact = argv.includes('--compact'), args = argv.filter((a) => a !== '--compact'), [cmd, file] = args;
  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') { out(HELP); return cmd ? 0 : 2; }
  let broken = false;
  const print = (v: unknown): void => out(`${JSON.stringify(v, (_, x: unknown) => (Number.isNaN(x) ? ((broken = true), 'NaN') : typeof x === 'number' && !Number.isFinite(x) ? String(x) : x instanceof Float64Array ? [...x] : x), compact ? 0 : 2)}\n`);
  const table = { solve: solveCmd, plan: planCmd, simulate: simulateCmd, estimate: estimateCmd } as const;
  try {
    if (cmd === 'robots') {
      if (!file) { out(`${Object.keys(CATALOG).join('\n')}\n`); return 0; }
      if (!Object.hasOwn(CATALOG, file)) throw new UsageError(`unknown robot "${file}"`);
      print(CATALOG[file]());
      return 0;
    }
    if (!Object.hasOwn(table, cmd)) throw new UsageError(`unknown command "${cmd}"`);
    if (!file) throw new UsageError('missing scene file');
    let scene: unknown;
    try { scene = JSON.parse(read(file)); } catch (e) { throw new UsageError(`cannot read ${file}: ${(e as Error).message}`); }
    if (typeof scene !== 'object' || scene === null || Array.isArray(scene)) throw new UsageError('a scene must be a JSON object');
    const r = table[cmd as keyof typeof table](scene as Record<string, unknown>);
    print(r);
    if (broken) { err('jointwise: the result is not a number; the input is out of range\n'); return 1; }
    return r.ok === false || r.status === 'infeasible' ? 1 : 0;
  } catch (e) {
    err(`jointwise: ${(e as Error).message}\n`);
    return e instanceof UsageError || e instanceof ModelError || e instanceof RangeError || e instanceof TypeError ? 2 : 1;
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  process.exitCode = run(process.argv.slice(2), (p) => readFileSync(p === '-' ? 0 : p, 'utf8'), (s) => process.stdout.write(s), (s) => process.stderr.write(s));
}
