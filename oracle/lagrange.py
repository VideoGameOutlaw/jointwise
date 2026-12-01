#!/usr/bin/env python3
"""Independent inverse-dynamics oracle (standard library only).

Reads {"items": [{"spec": robot, "cases": [{"q", "qd", "qdd"}]}]} on stdin; writes torques and energies per item.
Forces come from Lagrange's equation d/dt(dT/dqd) - dT/dq + dU/dq. Link velocities are complex-step derivatives of
the poses and the two outer derivatives are fourth-order central differences; no spatial algebra or Newton-Euler
recursion is involved. Revolute, prismatic and fixed joints only.
"""
import cmath
import json
import math
import sys


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def rot_axis(ax, t):
    n = math.sqrt(sum(x * x for x in ax))
    x, y, z = (v / n for v in ax)
    c, s = cmath.cos(t), cmath.sin(t)
    k = 1 - c
    return [[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k]]


def rpy(v):
    return matmul(rot_axis([0, 0, 1], v[2]), matmul(rot_axis([0, 1, 0], v[1]), rot_axis([1, 0, 0], v[0])))


class Robot:
    def __init__(self, spec):
        self.g = spec.get("gravity", [0, 0, -9.81])
        links = {l["name"]: l for l in spec["links"]}
        kids = {}
        for j in spec["joints"]:
            kids.setdefault(j["parent"], []).append(j)
        children = {j["child"] for j in spec["joints"]}
        root = next(l for l in spec["links"] if l["name"] not in children)
        self.order = []
        self.n = 0

        def visit(link, parent, joint):
            idx = -1
            if joint and joint["type"] in ("revolute", "prismatic"):
                idx = self.n
                self.n += 1
            me = len(self.order)
            self.order.append((links[link], parent, joint, idx))
            for j in kids.get(link, []):
                visit(j["child"], me, j)
        visit(root["name"], -1, None)

    def poses(self, q):
        out = []
        for link, parent, joint, idx in self.order:
            R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            p = [0, 0, 0]
            if joint:
                R = rpy(joint.get("rpy", [0, 0, 0]))
                p = list(joint.get("xyz", [0, 0, 0]))
                if joint["type"] == "revolute":
                    R = matmul(R, rot_axis(joint["axis"], q[idx]))
                elif joint["type"] == "prismatic":
                    a = joint["axis"]
                    n = math.sqrt(sum(x * x for x in a))
                    d = [q[idx] * x / n for x in a]
                    p = [p[i] + sum(R[i][k] * d[k] for k in range(3)) for i in range(3)]
            if parent >= 0:
                Rp, pp = out[parent]
                p = [pp[i] + sum(Rp[i][k] * p[k] for k in range(3)) for i in range(3)]
                R = matmul(Rp, R)
            out.append((R, p))
        return out

    def com(self, link, R, p):
        c = link.get("com", [0, 0, 0])
        return [p[i] + sum(R[i][k] * c[k] for k in range(3)) for i in range(3)]

    def potential(self, q):
        u = 0.0
        for (link, *_), (R, p) in zip(self.order, self.poses(q)):
            c = self.com(link, R, p)
            u -= link.get("mass", 0) * sum(self.g[i] * c[i].real for i in range(3))
        return u

    def kinetic(self, q, qd):
        e = 1e-30
        t = 0.0
        for (link, *_), (R, p) in zip(self.order, self.poses([a + 1j * e * b for a, b in zip(q, qd)])):
            c = self.com(link, R, p)
            v = [complex(x).imag / e for x in c]
            Rr = [[complex(x).real for x in row] for row in R]
            Rd = [[complex(x).imag / e for x in row] for row in R]
            # body angular velocity from R^T Rdot
            W = matmul([list(r) for r in zip(*Rr)], Rd)
            w = [W[2][1], W[0][2], W[1][0]]
            I = link.get("inertia", [0] * 6)
            M = [[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]]
            t += 0.5 * link.get("mass", 0) * sum(x * x for x in v)
            t += 0.5 * sum(w[i] * M[i][j] * w[j] for i in range(3) for j in range(3))
        return t

    def momentum(self, q, qd):
        t0 = self.kinetic(q, qd)
        out = []
        for k in range(self.n):
            e = [1.0 if i == k else 0.0 for i in range(self.n)]
            out.append(self.kinetic(q, [a + b for a, b in zip(qd, e)]) - t0 - self.kinetic(q, e))
        return out

    def inverse_dynamics(self, q, qd, qdd):
        def diff(f, h=1e-3):
            a, b, c, d = f(-2 * h), f(-h), f(h), f(2 * h)
            return [(w - 8 * x + 8 * y - z) / (12 * h) for w, x, y, z in zip(a, b, c, d)]

        def along(t):
            return self.momentum([x + v * t + 0.5 * a * t * t for x, v, a in zip(q, qd, qdd)], [v + a * t for v, a in zip(qd, qdd)])
        tau = diff(along)
        for k in range(self.n):
            def lag(s, k=k):
                x = list(q)
                x[k] += s
                return [self.kinetic(x, qd) - self.potential(x)]
            tau[k] -= diff(lag)[0]
        return tau


def main():
    data = json.load(sys.stdin)
    out = []
    for item in data["items"]:
        r = Robot(item["spec"])
        out.append({
            "tau": [r.inverse_dynamics(c["q"], c["qd"], c["qdd"]) for c in item["cases"]],
            "T": [r.kinetic(c["q"], c["qd"]) for c in item["cases"]],
            "U": [r.potential(c["q"]) for c in item["cases"]],
        })
    json.dump(out, sys.stdout)


main()
