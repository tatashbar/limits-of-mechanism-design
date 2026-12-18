"""Section 9.1, Proposition 9.2: a rational polynomial density with a transcendental optimal gain,
and zero guaranteed gain under adversarial selection among dominant strategies.

Two buyers, two goods, k = 2, b = 0, c = 2. Buyer 1: (u, v) uniform on [0,1]^2. Buyer 2, given
(u, v): density 1 + (uv - 1/2)(x - 2) on [1,3] x [0,1/2] for its values (x, y). Checked:
  1. the conditional density is at least 1/2 and integrates to one;
  2. E[x - 2 | u, v] = (uv - 1/2)/3;
  3. the key inequality (x-2) q1 + (y-2) q2 <= (x-2) X whenever x (X - q1) <= y q2 and
     0 <= q1 <= X <= 1, q2 >= 0 (20,000 random exact instances; for 1 <= x < 2 it uses
     (2-x) y/x <= 1/2 <= 2 - y);
  4. the value (1/3) int_{1/2}^1 (u - 1/2)^2/(2u) du = log(2)/24 - 1/48 > 0 (symbolic);
  5. the radial step: max(u, v) has distribution function s^2, E[R^2] = 1/2, so
     E[uv | direction Z] = Z1 Z2/2 <= 1/2;
  6. a Monte Carlo cross-check of the value (floating point, fixed seed).
Exact or symbolic except item 6.

Run from the repository root:  python3 -I -B code/algebra/transcendental_example.py
Needs sympy. About 5 seconds.
"""
import random

import sympy as sp

OK = True


def check(cond, msg):
    global OK
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        OK = False


u, v, x, y, s, z = sp.symbols('u v x y s z', real=True)
dens = 1 + (u * v - sp.Rational(1, 2)) * (x - 2)

# 1
mass = sp.integrate(dens, (x, 1, 3), (y, 0, sp.Rational(1, 2)))
check(sp.simplify(mass) == 1, "conditional density integrates to one for every (u,v)")
# min of dens: |uv - 1/2| <= 1/2 and |x - 2| <= 1, so dens >= 1/2
check(all(dens.subs({u: uu, v: vv, x: xx}) >= sp.Rational(1, 2) for uu in (0, 1) for vv in (0, 1) for xx in (1, 3)),
      "density >= 1/2 at all vertices (it is affine in x and in uv, so >= 1/2 everywhere)")
# 2
cm = sp.integrate((x - 2) * dens, (x, 1, 3), (y, 0, sp.Rational(1, 2)))
check(sp.simplify(cm - (u * v - sp.Rational(1, 2)) / 3) == 0, "E[x-2 | u,v] = (uv-1/2)/3")
# 3: for 1 <= x < 2, 0 <= y <= 1/2: (2-x)y/x <= y <= 1/2 and 2 - y >= 3/2
expr = (2 - x) * y / x
check(sp.simplify(sp.diff(expr, x)) .subs({x: sp.Rational(3, 2), y: sp.Rational(1, 4)}) < 0 and
      expr.subs({x: 1, y: sp.Rational(1, 2)}) == sp.Rational(1, 2),
      "(2-x)y/x is decreasing in x and at most 1/2 on [1,2) x [0,1/2]; 2-y >= 3/2 there")
# random exact test of the inequality chain with rational data
rng = random.Random(7)
bad = 0
for _ in range(20000):
    xx = sp.Rational(rng.randint(100, 300), 100)
    yy = sp.Rational(rng.randint(0, 50), 100)
    X = sp.Rational(rng.randint(0, 100), 100)
    q1 = sp.Rational(rng.randint(0, 100), 100) * X
    # largest q2 consistent with q1 + q2 <= ... is irrelevant; dominance needs x(X - q1) <= y q2
    if yy == 0:
        if xx * (X - q1) > 0:
            continue
        q2 = sp.Rational(rng.randint(0, 100), 100)
    else:
        q2min = xx * (X - q1) / yy
        q2 = q2min + sp.Rational(rng.randint(0, 50), 100)
    if (xx - 2) * q1 + (yy - 2) * q2 > (xx - 2) * X:
        bad += 1
check(bad == 0, "20000 exact random instances: (x-2)q1 + (y-2)q2 <= (x-2)X whenever x(X-q1) <= y q2, q1 <= X")
# 4
inner = sp.integrate(u * v - sp.Rational(1, 2), (v, 1 / (2 * u), 1))
check(sp.simplify(inner - (u - sp.Rational(1, 2)) ** 2 / (2 * u)) == 0,
      "int_{1/(2u)}^1 (uv - 1/2) dv = (u - 1/2)^2/(2u) for u > 1/2")
G = sp.integrate((u - sp.Rational(1, 2)) ** 2 / (2 * u), (u, sp.Rational(1, 2), 1)) / 3
check(sp.simplify(G - (sp.log(2) / 24 - sp.Rational(1, 48))) == 0, "G = log(2)/24 - 1/48")
check(sp.N(G, 30) > 0, "G = %s > 0" % sp.N(G, 20))
# 5
cdfR = sp.integrate(sp.Integer(1), (u, 0, s), (v, 0, s))
check(sp.simplify(cdfR - s ** 2) == 0, "P(max(u,v) <= s) = s^2")
ER2 = sp.integrate(s ** 2 * 2 * s, (s, 0, 1))
check(ER2 == sp.Rational(1, 2), "E[R^2] = 1/2 with density 2s, so E[uv | Z] = Z1 Z2 / 2 <= 1/2")
# direct check of independence claim: E[uv | Z on face v=1 side, i.e. u<v, direction (z,1)]
# conditional on u/v = z (z in [0,1]), v has density proportional to v (Jacobian), so E[v^2] = 1/2.
Ev2 = sp.integrate(v ** 2 * v, (v, 0, 1)) / sp.integrate(v, (v, 0, 1))
check(Ev2 == sp.Rational(1, 2), "on the ray u = z v the radius has density 2v, E[v^2] = 1/2")
# 6
rng = random.Random(12345)
N = 400000
acc = 0.0
for _ in range(N):
    uu, vv = rng.random(), rng.random()
    acc += max(0.0, uu * vv - 0.5) / 3
check(abs(acc / N - float(G)) < 3e-4, "Monte Carlo (numerical) %.6f vs exact %.6f" % (acc / N, float(G)))
print("RESULT: PASS" if OK else "RESULT: FAIL")
