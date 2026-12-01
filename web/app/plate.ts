import type { Pen } from './pen.ts';

export type Control =
  | { kind: 'button'; id: string; label: string; press(): void }
  | { kind: 'range'; id: string; label: string; min: number; max: number; step: number; get(): number; set(v: number): void; unit?: string }
  | { kind: 'select'; id: string; label: string; options: [string, string][]; get(): string; set(v: string): void }
  | { kind: 'check'; id: string; label: string; get(): boolean; set(v: boolean): void };

/** One page of the manual. Holds state and draws itself; it never touches the DOM, so it runs in Node too. */
export interface Plate {
  id: string;
  title: string;
  /** Numbered instructions printed beside the drawing. */
  steps: string[];
  controls: Control[];
  readouts(): [string, string][];
  /** Short sentence for assistive technology. */
  describe(): string;
  tick(dt: number): void;
  draw(p: Pen): void;
  down?(x: number, y: number): void;
  move?(x: number, y: number): void;
  up?(): void;
  /** Returns true when the key was used. */
  key?(k: string): boolean;
  /** Set for people who ask for reduced motion: results are shown without playing them back. */
  still?: boolean;
  running?: boolean;
}
/** Runs a search for at most `ms` milliseconds; true when it has finished. */
export function slice(t: Generator<undefined, unknown, undefined>, ms = 12): boolean {
  const end = performance.now() + ms;
  do if (t.next().done) return true; while (performance.now() < end);
  return false;
}
export const f2 = (x: number, n = 2): string => (Number.isFinite(x) ? x.toFixed(n).replace(/^-(0(\.0*)?)$/, '$1') : 'none');
