/** DOM glue: tabs, controls, pointer and keyboard input, the frame loop. */
import { Pen, type Ctx } from './pen.ts';
import type { Control, Plate } from './plate.ts';
import { ArmPlate } from './arm.ts';
import { RoutePlate } from './route.ts';
import { WalkPlate } from './walk.ts';
import { SlamPlate } from './slam.ts';
import { SwingPlate } from './swing.ts';
import { ParkPlate } from './park.ts';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const MAKE: { id: string; title: string; make: () => Plate; keys: string[] }[] = [
  { id: 'arm', title: 'Reach', make: () => new ArmPlate(), keys: ['Arrows|move the target', 'Page Up|and', 'Page Down|move it in and out', 'N|next posture'] },
  { id: 'route', title: 'Plan', make: () => new RoutePlate(), keys: ['Enter|plan', 'P|add a post', 'Delete|remove one', 'Arrows|look round'] },
  { id: 'walk', title: 'Step', make: () => new WalkPlate(), keys: ['Space|pause', 'P|push', 'Up|and', 'Down|change speed', 'Left|and', 'Right|look round'] },
  { id: 'slam', title: 'Map', make: () => new SlamPlate(), keys: ['Space|pause', 'R|start again'] },
  { id: 'swing', title: 'Swing', make: () => new SwingPlate(), keys: ['Enter|solve', 'Space|play again', 'P|nudge'] },
  { id: 'park', title: 'Park', make: () => new ParkPlate(), keys: ['Arrows|move the bay', 'S|switch between bay and car', '[|and', ']|turn it'] },
];

const canvas = $<HTMLCanvasElement>('view'), context = canvas.getContext('2d') as CanvasRenderingContext2D, live = new Map<string, Plate>(), pens = new Map<string, Pen>();
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let current: Plate, pen: Pen, refreshers: (() => void)[] = [], lastRead = 0, speak = 0, width = 0, height = 0;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text = ''): HTMLElementTagNameMap[K] { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; }

function build(c: Control, first: boolean): HTMLElement {
  if (c.kind === 'button') {
    const b = el('button', `act${first ? ' first' : ''}`, c.label);
    b.type = 'button'; b.id = `c-${c.id}`;
    b.addEventListener('click', () => { b.disabled = true; requestAnimationFrame(() => setTimeout(() => { c.press(); b.disabled = false; refresh(true); }, 0)); });
    return b;
  }
  const label = el('label', c.kind === 'check' ? 'check wide' : 'wide');
  if (c.kind === 'check') {
    const i = el('input'); i.type = 'checkbox'; i.id = `c-${c.id}`; i.checked = c.get();
    i.addEventListener('change', () => { c.set(i.checked); refresh(true); });
    refreshers.push(() => { i.checked = c.get(); });
    label.append(i, document.createTextNode(c.label));
    return label;
  }
  const top = el('span', 'top'), val = el('span', 'val');
  top.append(el('span', '', c.label), val);
  label.append(top);
  if (c.kind === 'range') {
    const i = el('input'); i.type = 'range'; i.id = `c-${c.id}`; i.min = String(c.min); i.max = String(c.max); i.step = String(c.step);
    const show = (): void => { i.value = String(c.get()); val.textContent = `${Number(c.get().toFixed(2))}${c.unit ? ` ${c.unit}` : ''}`; };
    i.addEventListener('input', () => { c.set(Number(i.value)); show(); });
    refreshers.push(show); show();
    label.append(i);
  } else {
    const s = el('select'); s.id = `c-${c.id}`;
    for (const [v, t] of c.options) { const o = el('option', '', t); o.value = v; s.append(o); }
    s.value = c.get();
    s.addEventListener('change', () => { c.set(s.value); refresh(true); });
    refreshers.push(() => { s.value = c.get(); });
    label.append(s);
  }
  return label;
}

function refresh(all = false): void {
  if (all) refreshers.forEach((f) => f());
  const rows = current.readouts(), dl = $('readouts');
  if (dl.children.length !== rows.length) dl.replaceChildren(...rows.map(() => { const d = el('div'); d.append(el('dt'), el('dd')); return d; }));
  rows.forEach(([k, v], i) => { const d = dl.children[i]; if (d.children[0].textContent !== k) d.children[0].textContent = k; if (d.children[1].textContent !== v) d.children[1].textContent = v; });
}

function open(id: string, focus = false): void {
  const i = Math.max(0, MAKE.findIndex((m) => m.id === id)), m = MAKE[i];
  let p = live.get(m.id);
  if (!p) {
    p = m.make();
    if (calm) { p.still = true; if (p.running) p.running = false; }
    live.set(m.id, p); pens.set(m.id, new Pen(context as unknown as Ctx));
  }
  current = p; pen = pens.get(m.id) as Pen;
  refreshers = [];
  $('no').textContent = String(i + 1); $('title').textContent = p.title;
  $('steps').replaceChildren(...p.steps.map((s) => el('li', '', s)));
  let first = true;
  $('controls').replaceChildren(...p.controls.map((c) => { const f = first && c.kind === 'button'; if (c.kind === 'button') first = false; return build(c, f); }));
  const keys = $('keys');
  keys.replaceChildren(document.createTextNode('Keys on the drawing: '));
  m.keys.forEach((k, n) => { const [a, b] = k.split('|'); keys.append(el('kbd', '', a), document.createTextNode(` ${b}${n === m.keys.length - 1 ? '.' : b === 'and' ? ' ' : ', '}`)); });
  // drawings that take no drags let a finger scroll the page
  canvas.style.touchAction = p.down ? 'none' : 'pan-y';
  canvas.setAttribute('aria-label', `${p.title}. ${p.steps[0]}`);
  for (const t of Array.from($('tabs').children) as HTMLElement[]) { const on = t.dataset.id === m.id; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; if (on && focus) t.focus(); }
  $('sheet').setAttribute('aria-labelledby', `tab-${m.id}`);
  if (location.hash !== `#${m.id}`) history.replaceState(null, '', `#${m.id}`);
  refresh(true);
}

MAKE.forEach((m, i) => {
  const t = el('button');
  t.type = 'button'; t.id = `tab-${m.id}`; t.dataset.id = m.id; t.setAttribute('role', 'tab'); t.setAttribute('aria-controls', 'sheet');
  t.append(el('b', '', String(i + 1)), el('span', '', m.title));
  t.addEventListener('click', () => open(m.id));
  t.addEventListener('keydown', (e) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    if (d) { e.preventDefault(); open(MAKE[(i + d + MAKE.length) % MAKE.length].id, true); }
    if (e.key === 'Home' || e.key === 'End') { e.preventDefault(); open(MAKE[e.key === 'Home' ? 0 : MAKE.length - 1].id, true); }
  });
  $('tabs').append(t);
});
$('controls').addEventListener('submit', (e) => e.preventDefault());

const at = (e: PointerEvent): [number, number] => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left - canvas.clientLeft, e.clientY - r.top - canvas.clientTop]; };
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); canvas.focus({ preventScroll: true }); current.down?.(...at(e)); });
canvas.addEventListener('pointermove', (e) => { if (e.buttons || e.pointerType === 'touch') current.move?.(...at(e)); });
for (const n of ['pointerup', 'pointercancel'] as const) canvas.addEventListener(n, () => { current.up?.(); refresh(true); });
canvas.addEventListener('keydown', (e) => { if (!e.metaKey && !e.ctrlKey && !e.altKey && current.key?.(e.key)) { e.preventDefault(); refresh(true); clearTimeout(speak); speak = window.setTimeout(() => { $('live').textContent = current.describe(); }, 700); } });
window.addEventListener('hashchange', () => { const id = location.hash.slice(1); if (MAKE.some((m) => m.id === id) && id !== current.id) open(id); });

function size(): void {
  const r = Math.min(2, window.devicePixelRatio || 1), w = canvas.clientWidth, h = canvas.clientHeight;
  if (w !== width || h !== height || canvas.width !== Math.round(w * r)) { width = w; height = h; canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
  context.setTransform(r, 0, 0, r, 0, 0);
}
let prev = performance.now();
function frame(now: number): void {
  const dt = Math.min(0.05, Math.max(0, (now - prev) / 1000));
  prev = now;
  size();
  current.tick(dt);
  pen.begin(width, height);
  current.draw(pen);
  if (now - lastRead > 150) { lastRead = now; refresh(); }
  requestAnimationFrame(frame);
}
open(location.hash.slice(1) || 'arm');
requestAnimationFrame(frame);
