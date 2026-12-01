/** Seeded random numbers (sfc32), so every run and test is reproducible. */
export class Rng {
  private a: number;
  private b: number;
  private c: number;
  private ctr: number;
  private spare: number | null = null;
  constructor(seed: number) {
    this.a = seed | 0; this.b = 0x9e3779b9 | 0; this.c = 0x243f6a88 | 0; this.ctr = 1;
    for (let i = 0; i < 16; i++) this.next();
  }
  /** Uniform in [0, 1). */
  next(): number {
    const t = (this.a + this.b + this.ctr) | 0;
    this.ctr = (this.ctr + 1) | 0;
    this.a = this.b ^ (this.b >>> 9);
    this.b = (this.c + (this.c << 3)) | 0;
    this.c = ((this.c << 21) | (this.c >>> 11)) + t | 0;
    return (t >>> 0) / 4294967296;
  }
  range(lo: number, hi: number): number { return lo + (hi - lo) * this.next(); }
  int(n: number): number { return Math.floor(this.next() * n); }
  normal(): number {
    if (this.spare !== null) { const s = this.spare; this.spare = null; return s; }
    const u = Math.sqrt(-2 * Math.log(1 - this.next())), v = 2 * Math.PI * this.next();
    this.spare = u * Math.sin(v);
    return u * Math.cos(v);
  }
  vec(n: number, s = 1): number[] { return Array.from({ length: n }, () => this.range(-s, s)); }
  gauss(n: number, s = 1): number[] { return Array.from({ length: n }, () => s * this.normal()); }
}
