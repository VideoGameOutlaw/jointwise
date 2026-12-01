/** Renders docs/plates.svg: the six plates, drawn by the same code as the page. */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { SvgCtx } from './svgctx.ts';
import { Pen } from '../web/app/pen.ts';
import type { Plate } from '../web/app/plate.ts';
import { ArmPlate } from '../web/app/arm.ts';
import { RoutePlate } from '../web/app/route.ts';
import { WalkPlate } from '../web/app/walk.ts';
import { SlamPlate } from '../web/app/slam.ts';
import { SwingPlate, finish, planSwing } from '../web/app/swing.ts';
import { ParkPlate } from '../web/app/park.ts';

const W = 400, H = 300, run = (p: Plate, n: number, dt = 0.02): Plate => { for (let i = 0; i < n; i++) p.tick(dt); return p; };
const arm = run(new ArmPlate(), 120), route = new RoutePlate();
route.plan(); run(route, 45);
const walk = new WalkPlate();
for (let i = 0; i < 150; i++) { for (let k = 0; k < 4; k++) walk.w.step(2.5e-3); }
const slam = new SlamPlate();
for (let i = 0; i < 104; i++) slam.advance();
run(slam, 1); slam.running = false; run(slam, 80);
const swing = new SwingPlate();
swing.plan = finish(planSwing('cart-pole', 12)); swing.replay(); run(swing, 78);
const park = new ParkPlate();
park.solve(); run(park, 120);
const cells = ([arm, route, walk, slam, swing, park] as Plate[]).map((p, i) => {
  const c = new SvgCtx(), pen = new Pen(c);
  pen.begin(W, H); p.draw(pen);
  if (c.bad) throw new Error(`${p.id}: ${c.bad} bad coordinates`);
  const x = (i % 3) * (W + 12), y = Math.floor(i / 3) * (H + 46);
  return `<svg x="${x}" y="${y + 34}" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${c.out.join('')}</svg><rect x="${x}" y="${y + 34}" width="${W}" height="${H}" fill="none" stroke="#1f2d3d" stroke-width="1.5"/><text x="${x}" y="${y + 25}" font-family="Helvetica, Arial, sans-serif" font-size="26" font-weight="800" fill="#cf3f24">${i + 1}</text><text x="${x + 24}" y="${y + 25}" font-family="Helvetica, Arial, sans-serif" font-size="17" font-weight="700" fill="#1f2d3d">${p.title}</text>`;
});
const w = 3 * W + 24 + 40, h = 2 * (H + 46) + 34;
const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="Six plates: reach, plan, step, map, swing, park"><rect width="${w}" height="${h}" fill="#f4f0e4"/><g transform="translate(20 14)">${cells.join('')}</g></svg>\n`;
writeFileSync(fileURLToPath(new URL('../docs/plates.svg', import.meta.url)), svg);
console.log(`docs/plates.svg ${(svg.length / 1024).toFixed(0)} KiB`);
