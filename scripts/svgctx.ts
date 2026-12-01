/** Records the drawing calls the pen uses as SVG, for figures and for tests. */
import type { Ctx } from '../web/app/pen.ts';

const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const n = (x: number): string => String(Math.round(x * 10) / 10);
export class SvgCtx implements Ctx {
  lineWidth = 1; strokeStyle: unknown = '#000'; fillStyle: unknown = '#000'; font = '12px sans-serif'; textAlign = 'left'; textBaseline = 'alphabetic'; lineCap = 'butt'; lineJoin = 'miter'; globalAlpha = 1;
  out: string[] = [];
  /** Coordinates that were not finite numbers. */
  bad = 0;
  private d = '';
  private dash: number[] = [];
  private pt(x: number, y: number): string { if (!Number.isFinite(x) || !Number.isFinite(y)) this.bad++; return `${n(x)} ${n(y)}`; }
  private op(): string { return this.globalAlpha < 1 ? ` opacity="${n(this.globalAlpha)}"` : ''; }
  beginPath(): void { this.d = ''; }
  moveTo(x: number, y: number): void { this.d += `M${this.pt(x, y)}`; }
  lineTo(x: number, y: number): void { this.d += `L${this.pt(x, y)}`; }
  closePath(): void { this.d += 'Z'; }
  fill(): void { this.out.push(`<path d="${this.d}" fill="${String(this.fillStyle)}"${this.op()}/>`); }
  stroke(): void { this.out.push(`<path d="${this.d}" fill="none" stroke="${String(this.strokeStyle)}" stroke-width="${n(this.lineWidth)}" stroke-linecap="round" stroke-linejoin="round"${this.dash.length ? ` stroke-dasharray="${this.dash.join(' ')}"` : ''}${this.op()}/>`); }
  setLineDash(d: number[]): void { this.dash = d; }
  fillText(s: string, x: number, y: number): void {
    const [, w, size] = /(\d+) (\d+)px/.exec(this.font) ?? ['', '400', '12'];
    this.out.push(`<text x="${n(x)}" y="${n(y + (this.textBaseline === 'middle' ? Number(size) * 0.36 : 0))}" font-family="Helvetica, Arial, sans-serif" font-size="${size}" font-weight="${w}" fill="${String(this.fillStyle)}" text-anchor="${this.textAlign === 'center' ? 'middle' : this.textAlign === 'right' ? 'end' : 'start'}">${esc(s)}</text>`);
  }
  measureText(s: string): { width: number } { return { width: s.length * 6 }; }
  clearRect(): void { this.out = []; }
  fillRect(x: number, y: number, w: number, h: number): void { this.pt(x, y); this.out.push(`<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" fill="${String(this.fillStyle)}"/>`); }
}
