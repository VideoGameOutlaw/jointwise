// Plants one bug at a time in a scratch copy and checks that the named test file fails.
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const M = [
  ['src/dyn/dynamics.ts', 'acc(ai, crossM(k.v[i], k.S[s]), qd[s]); }\n    a.push(ai);\n    const fi', 'acc(ai, crossM(k.v[i], k.S[s]), 0); }\n    a.push(ai);\n    const fi', 'dynamics'],
  ['src/dyn/dynamics.ts', 'acc(fi, crossF(k.v[i], mat6v(I[i], k.v[i])));', '', 'dynamics'],
  ['src/dyn/dynamics.ts', 'acc(pa, mat6v(Ia, c[i]));', '', 'dynamics'],
  ['src/dyn/derivatives.ts', '0.5 * (a[i] - b[i] + c[i])', '0.5 * (a[i] - b[i] - c[i])', 'dynamics'],
  ['src/dyn/derivatives.ts', '2 * z + Ip[t] + Sf[t]', '2 * z + Ip[t]', 'dynamics'],
  ['src/dyn/integrators.ts', 'dH[i] = gq[i] - dk[i]', 'dH[i] = gq[i] + dk[i]', 'dynamics'],
  ['src/model/model.ts', 'T = expSE3(tw)', 'T = { R: [], p: [tw[3], tw[4], tw[5]] as V3 }', 'dynamics'],
  ['src/dyn/contact.ts', 'k = r > lim ?', 'k = r > 1.1 * lim ?', 'contact'],
  ['src/kin/ik6r.ts', 'q3 = wrap(-(e - phi))', 'q3 = wrap(-(e + phi))', 'kin'],
  ['src/kin/ik6r.ts', 'for (const w of [1, -1] as const)', 'for (const w of [1] as const)', 'kin'],
  ['src/model/urdf.ts', "g('ixy'), g('iyy')", "-g('ixy'), g('iyy')", 'kin'],
  ['src/plan/gjk.ts', 'if (h - best.d < 1e-10 * scale) break;', 'if (h - best.d < 1e-1 * scale) break;', 'collision'],
  ['src/plan/gjk.ts', 'norm3(MA.w) * radiusOf(A) + ', '', 'collision'],
  ['src/plan/scene.ts', 'return this.selfPairs.length ? 2 * w : w;', 'return 0.1 * w;', 'collision'],
  ['src/plan/scene.ts', 'Math.max(0, best)', 'best', 'collision'],
  ['src/plan/curves.ts', "add('LRSLR', t, -Math.PI / 2, u, -Math.PI / 2, v);", '', 'curves'],
  ['src/plan/curves.ts', "add('LRLR', t, u, u, v);", '', 'curves'],
  ['src/plan/curves.ts', 'all(x * Math.cos(phi) + y * Math.sin(phi), x * Math.sin(phi) - y * Math.cos(phi), phi, true);', '', 'curves'],
  ['src/plan/curves.ts', 'for (const side of [1, -1])', 'for (const side of [1])', 'curves'],
  ['src/plan/toppra.ts', 'hi = Math.min(hi, (-c - b * x) / a);\n    const u', 'hi = Math.min(hi, (-c) / a);\n    const u', 'planning'],
  ['src/plan/cbs.ts', 'if (t && at(i, t) === at(j, t - 1)', 'if (false && at(i, t) === at(j, t - 1)', 'planning'],
  ['src/plan/cbs.ts', 'hold = Math.max(hold, c.t + 1)', 'hold = 0', 'planning'],
  ['src/opt/qp.ts', '- aff.ds[i] * aff.dz[i]', '+ 40 * aff.ds[i] * aff.dz[i]', 'opt'],
  ['src/opt/nlp.ts', '(h / 8) * (fa[i] - fb[i])', '(h / 8) * (fb[i] - fa[i])', 'opt'],
  ['src/opt/ilqr.ts', 'lam[k][i] = Math.max(0, lam[k][i] + rho * g[i])', 'lam[k][i] = 5 * rho', 'opt'],
  ['src/opt/certify.ts', '(binom(j, k) / binom(n, k)) * e[k]', '0.5 * (binom(j, k) / binom(n, k)) * e[k]', 'collision'],
  ['src/ctl/lqr.ts', 'W.mul(Q).mul(Agi).scale(2 * g)', 'W.mul(Q).mul(Agi).scale(g)', 'control'],
  ['src/ctl/control.ts', 'b: 2 * norm(v) ** 2 + (k1 + k2) * hd', 'b: -2 * norm(v) ** 2 + 20 * hd', 'control'],
  ['src/ctl/roa.ts', 'return { ok: false, boxes, inner, outer, counterexample: [mx, my] };', 'continue;', 'control'],
  ['src/ctl/wbc.ts', 'b[6 + i] = -gc[i] - 20 * vc[i]', 'b[6 + i] = 3 + gc[i]', 'control'],
  ['src/est/filters.ts', 'r3mat(JrSO3(th)).scale(-dt)', 'r3mat(JrSO3(th)).scale(dt)', 'estimation'],
  ['src/est/filters.ts', "P: I.mul(b.P).mul(I.T).plus(K.mul(R).mul(K.T)).sym()", 'P: I.mul(b.P).scale(0.5).sym()', 'estimation'],
  ['src/est/preintegration.ts', 'plus(RaX.mul(this.JRg), -0.5 * dt * dt)', 'plus(RaX.mul(this.JRg), 0.5 * dt * dt)', 'estimation'],
  ['src/est/graph.ts', 'd[0] * sd - d[1] * cd', 'd[0] * sd + d[1] * cd', 'estimation'],
  ['src/est/graph.ts', 'beta = -s * r + c * beta', 'beta = s * r + c * beta', 'estimation'],
  ['src/math/sparse.ts', 'dk -= lki * yi;', 'dk -= 0.5 * lki * yi;', 'math'],
];
const filter = process.argv[2];
let killed = 0, total = 0;
const bad = [];
const dir = mkdtempSync(join(tmpdir(), 'jointwise-mutants-'));
try {
  for (const d of ['src', 'test', 'oracle', 'examples', 'package.json']) cpSync(join(root, d), join(dir, d), { recursive: true });
  for (const [file, a, b, suite] of M) {
    if (filter && suite !== filter) continue;
    const path = join(dir, file), src = readFileSync(path, 'utf8');
    total++;
    if (!src.includes(a)) { bad.push(`${file}: pattern not found: ${a}`); continue; }
    writeFileSync(path, src.replace(a, () => b));
    const r = spawnSync(process.execPath, ['--test', join(dir, `test/${suite}.test.ts`)], { cwd: dir, encoding: 'utf8', timeout: 240000 });
    writeFileSync(path, src);
    if (r.status !== 0) { killed++; console.log(`caught   ${suite.padEnd(10)} ${file}: ${b.slice(0, 60) || '(deleted) ' + a.slice(0, 50)}`); }
    else { bad.push(`${file}: ${b}`); console.log(`SURVIVED ${suite.padEnd(10)} ${file}: ${b.slice(0, 60)}`); }
  }
} finally { if (existsSync(dir)) rmSync(dir, { recursive: true, force: true }); }
console.log(`${killed}/${total} planted bugs caught`);
if (bad.length) { console.error(bad.join('\n')); process.exitCode = 1; }
