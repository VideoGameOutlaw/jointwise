/** A URDF subset: links with inertial and primitive collision shapes, joints of five types, limits and dynamics. */
import { rmul, rT, type V3 } from '../math/lie.ts';
import { ModelError, rpy, type JointSpec, type JointType, type LinkSpec, type RobotSpec, type ShapeSpec } from './model.ts';

export interface XmlNode { tag: string; attrs: Record<string, string>; children: XmlNode[] }

const ENT: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };
const MAX_DEPTH = 200;

/** Small strict XML reader (elements, attributes, comments, declarations; text is ignored, DOCTYPE refused). */
export function parseXml(src: string): XmlNode {
  let i = 0;
  const bad = (m: string): never => {
    const line = src.slice(0, i).split('\n').length;
    throw new ModelError(`XML line ${line}: ${m}`);
  };
  const stack: XmlNode[] = [];
  let root: XmlNode | null = null;
  const isName = (c: string): boolean => /[A-Za-z0-9_:.\-]/.test(c);
  const name = (): string => {
    const s = i;
    while (i < src.length && isName(src[i])) i++;
    if (s === i) bad('expected a name');
    return src.slice(s, i);
  };
  const ws = (): void => { while (i < src.length && /\s/.test(src[i])) i++; };
  while (i < src.length) {
    if (src[i] !== '<') {
      const n = src.indexOf('<', i), t = src.slice(i, n < 0 ? undefined : n);
      if (!stack.length && t.trim()) bad('text outside the root element');
      i = n < 0 ? src.length : n;
      continue;
    }
    if (src.startsWith('<!--', i)) { const e = src.indexOf('-->', i + 4); if (e < 0) bad('unterminated comment'); i = e + 3; continue; }
    if (src.startsWith('<?', i)) { const e = src.indexOf('?>', i + 2); if (e < 0) bad('unterminated declaration'); i = e + 2; continue; }
    if (src.startsWith('<!', i)) bad('DOCTYPE and CDATA are not supported');
    if (src[i + 1] === '/') {
      i += 2;
      const n = name();
      ws();
      if (src[i] !== '>') bad('malformed closing tag');
      i++;
      const top = stack.pop();
      if (!top || top.tag !== n) bad(`closing tag ${n} does not match`);
      continue;
    }
    i++;
    const node: XmlNode = { tag: name(), attrs: Object.create(null) as Record<string, string>, children: [] };
    let selfClose = false;
    for (;;) {
      ws();
      if (i >= src.length) bad('unterminated tag');
      if (src[i] === '>') { i++; break; }
      if (src.startsWith('/>', i)) { i += 2; selfClose = true; break; }
      const k = name();
      ws();
      if (src[i] !== '=') bad(`attribute ${k} has no value`);
      i++; ws();
      const qch = src[i];
      if (qch !== '"' && qch !== "'") bad('attribute value must be quoted');
      const e = src.indexOf(qch, i + 1);
      if (e < 0) bad('unterminated attribute');
      if (k in node.attrs) bad(`duplicate attribute ${k}`);
      node.attrs[k] = src.slice(i + 1, e).replace(/&([a-z]+);/g, (_, n: string) => ENT[n] ?? bad(`unknown entity ${n}`));
      i = e + 1;
    }
    if (stack.length) stack[stack.length - 1].children.push(node);
    else if (root) bad('more than one root element');
    else root = node;
    if (!selfClose) stack.push(node);
    if (stack.length > MAX_DEPTH) bad('nested too deeply');
  }
  if (stack.length) bad(`element ${stack[stack.length - 1].tag} is never closed`);
  return root ?? bad('empty document');
}

const child = (n: XmlNode, tag: string): XmlNode | undefined => n.children.find((c) => c.tag === tag);
function number(s: string | undefined, what: string, dflt?: number): number {
  if (s === undefined) { if (dflt !== undefined) return dflt; throw new ModelError(`missing ${what}`); }
  const v = s.trim() === '' ? NaN : Number(s);
  if (!Number.isFinite(v)) throw new ModelError(`${what}: "${s}" is not a finite number`);
  return v;
}
function triple(s: string | undefined, what: string, dflt: V3): V3 {
  if (s === undefined) return [...dflt] as V3;
  const p = s.trim().split(/\s+/).map((x) => number(x, what));
  if (p.length !== 3) throw new ModelError(`${what} needs three numbers`);
  return p as V3;
}
const need = (s: string | undefined, what: string): string => { if (!s) throw new ModelError(`missing ${what}`); return s; };
const origin = (n: XmlNode): { xyz: V3; rpy: V3 } => {
  const o = child(n, 'origin');
  return { xyz: triple(o?.attrs.xyz, 'origin xyz', [0, 0, 0]), rpy: triple(o?.attrs.rpy, 'origin rpy', [0, 0, 0]) };
};

const JOINTS: Record<string, JointType> = { revolute: 'revolute', continuous: 'revolute', prismatic: 'prismatic', fixed: 'fixed', floating: 'floating', spherical: 'spherical' };

/** Parses a URDF string to a description. Mesh geometry is skipped and listed in `warnings`. */
export function parseUrdf(src: string): { spec: RobotSpec; warnings: string[] } {
  const root = parseXml(src), warnings: string[] = [];
  if (root.tag !== 'robot') throw new ModelError('the root element must be robot');
  const links: LinkSpec[] = [], joints: JointSpec[] = [];
  for (const n of root.children) {
    if (n.tag === 'link') {
      const l: LinkSpec = { name: need(n.attrs.name, 'link name') };
      const inr = child(n, 'inertial');
      if (inr) {
        const o = origin(inr), I = child(inr, 'inertia')?.attrs ?? {};
        l.mass = number(child(inr, 'mass')?.attrs.value, `mass of ${l.name}`);
        l.com = o.xyz;
        const g = (k: string): number => number(I[k], k, 0), R = rpy(o.rpy);
        const C = rmul(rmul(R, [g('ixx'), g('ixy'), g('ixz'), g('ixy'), g('iyy'), g('iyz'), g('ixz'), g('iyz'), g('izz')]), rT(R));
        l.inertia = [C[0], C[4], C[8], C[1], C[2], C[5]];
      }
      const shapes: ShapeSpec[] = [];
      for (const c of n.children) if (c.tag === 'collision') {
        const geo = child(c, 'geometry')?.children[0];
        if (!geo) throw new ModelError(`collision of ${l.name} has no geometry`);
        const o = origin(c);
        if (geo.tag === 'box') shapes.push({ type: 'box', size: triple(geo.attrs.size, 'box size', [1, 1, 1]), ...o });
        else if (geo.tag === 'sphere') shapes.push({ type: 'sphere', radius: number(geo.attrs.radius, 'radius'), ...o });
        else if (geo.tag === 'cylinder' || geo.tag === 'capsule') shapes.push({ type: geo.tag, radius: number(geo.attrs.radius, 'radius'), length: number(geo.attrs.length, 'length'), ...o });
        else warnings.push(`link ${l.name}: ${geo.tag} geometry skipped`);
      }
      if (shapes.length) l.shapes = shapes;
      links.push(l);
    } else if (n.tag === 'joint') {
      const name = need(n.attrs.name, 'joint name'), t = need(n.attrs.type, `type of ${name}`);
      if (!Object.hasOwn(JOINTS, t)) throw new ModelError(`joint ${name}: type ${t} is not supported`);
      const lim = child(n, 'limit')?.attrs, dyn = child(n, 'dynamics')?.attrs, o = origin(n);
      const j: JointSpec = {
        name, type: JOINTS[t], parent: need(child(n, 'parent')?.attrs.link, `parent of ${name}`), child: need(child(n, 'child')?.attrs.link, `child of ${name}`),
        ...o, axis: triple(child(n, 'axis')?.attrs.xyz, 'axis', [1, 0, 0]),
      };
      if (lim) {
        if (t !== 'continuous') { j.lower = number(lim.lower, 'lower', 0); j.upper = number(lim.upper, 'upper', 0); }
        j.effort = number(lim.effort, 'effort', Infinity); j.velocity = number(lim.velocity, 'velocity', Infinity);
      } else if (t === 'revolute' || t === 'prismatic') throw new ModelError(`joint ${name}: ${t} joints need a limit element`);
      if (dyn) j.damping = number(dyn.damping, 'damping', 0);
      if (child(n, 'mimic')) warnings.push(`joint ${name}: mimic ignored`);
      joints.push(j);
    } else if (n.tag !== 'material' && n.tag !== 'transmission' && n.tag !== 'gazebo') warnings.push(`element ${n.tag} ignored`);
  }
  return { spec: { name: root.attrs.name || 'robot', links, joints }, warnings };
}
