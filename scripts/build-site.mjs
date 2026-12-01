// Assembles the static site: compiled modules plus the HTML and CSS. No bundler.
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url)), dist = join(root, 'dist'), site = join(root, 'site');
if (!existsSync(join(dist, 'web/app/main.js'))) throw new Error('compile first: npm run build');
rmSync(site, { recursive: true, force: true });
mkdirSync(site);
for (const f of ['index.html', 'style.css']) cpSync(join(root, 'web', f), join(site, f));
// keep only the modules the page reaches, at the same relative paths
const seen = new Set();
const out = (p) => join(site, p.startsWith('web/') ? p.slice(4) : p);
const visit = (rel) => {
  if (seen.has(rel)) return;
  seen.add(rel);
  let src = readFileSync(join(dist, rel), 'utf8');
  for (const m of src.matchAll(/(?:from|import)\s*['"](\.[^'"]+)['"]/g)) visit(join(dirname(rel), m[1]));
  // web/app/x.js moves up one level, so ../../src becomes ../src
  if (rel.startsWith('web/')) src = src.replaceAll("'../../src/", "'../src/").replaceAll('"../../src/', '"../src/');
  mkdirSync(dirname(out(rel)), { recursive: true });
  writeFileSync(out(rel), src);
};
visit('web/app/main.js');
writeFileSync(join(site, '.nojekyll'), '');
const size = (d) => readdirSync(d, { withFileTypes: true }).reduce((s, e) => s + (e.isDirectory() ? size(join(d, e.name)) : statSync(join(d, e.name)).size), 0);
for (const r of seen) for (const m of readFileSync(out(r), 'utf8').matchAll(/from\s*['"](\.[^'"]+)['"]/g)) if (!existsSync(resolve(dirname(out(r)), m[1]))) throw new Error(`${r} imports missing ${m[1]}`);
console.log(`site: ${seen.size} modules, ${(size(site) / 1024).toFixed(0)} KiB`);
