"""Appendix A: the separate revenue example (m specialists and one flexible buyer).

Specialist j: value X_j for item j with survival S(t) = 1/(2(t-1)) on [3/2, 3), (4-t)/4 on [3, 4];
the flexible buyer F: values v_j ~ U[1, 2]; R_d = best revenue from one buyer with d iid U[0,1]
values. Checked:
  1. S is a survival function: S(3/2) = 1, continuous at 3, S(4) = 0, decreasing;
  2. the virtual value phi = t - S/(-S') is 1 on (3/2, 3) and 2t - 4 on (3, 4]; E[phi(X)] = 3/2;
     P(X_j < 3) = 3/4; phi >= 2 >= v_j off L = {X_j < 3};
  3. unit demand: int_0^1 [(d+1) r^d - 1]_+ dr = h(1 - h^d), h = (d+1)^(-1/d), d = 1..5; R_1 = 1/4;
  4. two additive goods: a = 2/3, b = (4 - sqrt 2)/3, s = b - a; int_s^1 D = 1 - s; 3(1 - a) = 1;
     R_2 = 2a(1-a)s + b((1-s)^2 - (a-s)^2/2) = 4/9 + 2 sqrt 2/27 from the menu areas; the menu
     choice on a 201 x 201 grid agrees with the regions of the text (floating point);
  5. the revenue identity at m = 2: 107/32 + sqrt 2/24 (additive) and 3 + 3/32 + sqrt 3/8 (unit
     demand); separate sale 27/8 is lower;
  6. the construction at m = 2 (additive) earns exactly the identity;
  7. a Monte Carlo simulation of the m = 2 additive construction (floating point, fixed seed).
Symbolic and exact except items 4 (grid) and 7.

Run from the repository root:  python3 -I -B code/revenue/revenue_example.py
Needs sympy. About 10 seconds.
"""
import random

import sympy as sp

OK = True


def check(cond, msg):
    global OK
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        OK = False


t, r, x, y = sp.symbols('t r x y', real=True)
half = sp.Rational(1, 2)
S1 = 1 / (2 * (t - 1))
S2 = (4 - t) / 4
# 1
check(S1.subs(t, sp.Rational(3, 2)) == 1 and S1.subs(t, 3) == S2.subs(t, 3) == sp.Rational(1, 4) and S2.subs(t, 4) == 0,
      "S(3/2) = 1, S continuous at 3 with value 1/4, S(4) = 0")
check(sp.simplify(sp.diff(S1, t)) .subs(t, 2) < 0 and sp.diff(S2, t) < 0, "S decreasing on both pieces")
# 2
phi1 = sp.simplify(t - S1 / (-sp.diff(S1, t)))
phi2 = sp.simplify(t - S2 / (-sp.diff(S2, t)))
check(phi1 == 1 and sp.simplify(phi2 - (2 * t - 4)) == 0, "phi = 1 on (3/2,3) and 2t - 4 on (3,4]")
f1, f2 = -sp.diff(S1, t), -sp.diff(S2, t)
Ephi = sp.integrate(phi1 * f1, (t, sp.Rational(3, 2), 3)) + sp.integrate(phi2 * f2, (t, 3, 4))
check(sp.simplify(Ephi - sp.Rational(3, 2)) == 0, "E[phi(X)] = 3/2")
check(1 - S1.subs(t, 3) == sp.Rational(3, 4), "P(X_j < 3) = 3/4")
check(phi2.subs(t, 3) == 2, "phi(3+) = 2 >= 1 = phi(3-): phi nondecreasing; phi >= 2 >= v_j off L")
# 3
for d in range(1, 6):
    h = (d + 1) ** sp.Rational(-1, d)
    bound = sp.integrate((d + 1) * r ** d - 1, (r, h, 1))
    check(sp.simplify(bound - h * (1 - h ** d)) == 0 and sp.simplify(h * (1 - h ** d) - h * (1 - sp.Integer(1) / (d + 1))) == 0,
          "unit demand d=%d: envelope bound = h(1-h^d) = %s" % (d, sp.nsimplify(sp.simplify(h * (1 - h ** d)))))
check(sp.Rational(1, 2) * (1 - sp.Rational(1, 2)) == sp.Rational(1, 4), "R_1 = 1/4")
R2u = sp.simplify(3 ** sp.Rational(-1, 2) * (1 - sp.Rational(1, 3)))
check(sp.simplify(R2u - 2 * sp.sqrt(3) / 9) == 0, "unit demand R_2 = 2 sqrt3 / 9")
# 4
a = sp.Rational(2, 3)
b = (4 - sp.sqrt(2)) / 3
s = sp.simplify(b - a)
check(sp.simplify(s - (2 - sp.sqrt(2)) / 3) == 0, "s = b - a = (2 - sqrt2)/3")
check(sp.N(s) < sp.N(b / 2) < sp.N(a), "s < b/2 < a")
Dint = 3 * (sp.integrate(1 - (b - y), (y, s, b / 2)) + sp.integrate(1 - y, (y, b / 2, 1)))
check(sp.simplify(Dint - 3 * ((1 - s) ** 2 / 2 - (a - s) ** 2 / 4)) == 0, "int_s^1 D = 3((1-s)^2/2 - (a-s)^2/4)")
check(sp.simplify(Dint - (1 - s)) == 0, "int_s^1 D = 1 - s")
check(3 * (1 - a) == 1, "3(1 - a) = 1, and D(y) = 3(1 - y) = 1 exactly at y = a")
R2 = 2 * a * (1 - a) * s + b * ((1 - s) ** 2 - (a - s) ** 2 / 2)
check(sp.simplify(R2 - (sp.Rational(4, 9) + 2 * sp.sqrt(2) / 27)) == 0, "R_2 (additive) = 4/9 + 2 sqrt2/27 from menu areas")
# direct integration of the menu payment over the square (regions: single goods and bundle)
area_single = (1 - a) * s
area_none = a ** 2 - (a - s) ** 2 / 2
area_bundle = 1 - area_none - 2 * area_single
check(sp.simplify(area_bundle - ((1 - s) ** 2 - (a - s) ** 2 / 2)) == 0, "bundle area = (1-s)^2 - (a-s)^2/2")
# exact pointwise menu choice on a rational grid agrees with the region description
bad = 0
af, bf, sf = float(a), float(b), float(s)
for i in range(201):
    for j in range(201):
        xx, yy = i / 200, j / 200
        opts = [0.0, xx - af, yy - af, xx + yy - bf]
        k = max(range(4), key=lambda q: opts[q])
        if abs(sorted(opts)[-1] - sorted(opts)[-2]) < 1e-12:
            continue
        reg = 0
        if xx >= af and yy <= sf:
            reg = 1
        elif yy >= af and xx <= sf:
            reg = 2
        elif xx >= sf and yy >= sf and xx + yy >= bf:
            reg = 3
        bad += (reg != k)
check(bad == 0, "menu choice on a 201x201 grid agrees with the four regions of the text")
# 5
R1 = sp.Rational(1, 4)
Radd = sp.simplify(3 + sp.Rational(9, 16) * R2 + sp.Rational(6, 16) * R1)
Runit = sp.simplify(3 + sp.Rational(9, 16) * R2u + sp.Rational(6, 16) * R1)
check(sp.simplify(Radd - (sp.Rational(107, 32) + sp.sqrt(2) / 24)) == 0, "additive m=2: 107/32 + sqrt2/24 = %s" % sp.N(Radd, 12))
check(sp.simplify(Runit - (3 + sp.Rational(3, 32) + sp.sqrt(3) / 8)) == 0, "unit demand m=2: 3 + 3/32 + sqrt3/8 = %s" % sp.N(Runit, 12))
sep = 2 * (sp.Rational(3, 2) + sp.Rational(3, 4) * R1)
check(sep == sp.Rational(27, 8) and sp.N(Radd) > sep, "separate sale 27/8 < additive optimum")
# 6 construction revenue, m = 2, additive
Pr2 = area_single + area_bundle          # P(F takes item j) under the two-good menu
ET = sp.Rational(3, 4) * Pr2 + sp.Rational(1, 4) * half   # other specialist in L w.p. 3/4
spec = 2 * (sp.Rational(3, 2) - sp.Rational(3, 4) * ET)
Fpay = sp.Rational(9, 16) * (R2 + 2 * Pr2) + 2 * sp.Rational(3, 16) * (R1 + half)
check(sp.simplify(spec + Fpay - Radd) == 0, "construction revenue at m=2 equals the identity exactly")
# 7 Monte Carlo
rng = random.Random(2026)


def draw_X():
    U = rng.random()           # S(X) = U
    return 1 + 1 / (2 * U) if U > 0.25 else 4 - 4 * U


N = 300000
tot = 0.0
for _ in range(N):
    X = [draw_X(), draw_X()]
    vF = [1 + rng.random(), 1 + rng.random()]
    L = [X[j] < 3 for j in range(2)]

    def F_takes(Lset):
        xs = [vF[j] - 1 for j in range(2)]
        if Lset[0] and Lset[1]:
            opts = {(): 0.0, (0,): xs[0] - af, (1,): xs[1] - af, (0, 1): xs[0] + xs[1] - bf}
            best = max(opts, key=lambda kk: opts[kk])
            pay = {(): 0.0, (0,): af, (1,): af, (0, 1): bf}[best]
            return set(best), pay
        for j in range(2):
            if Lset[j]:
                return ({j}, 0.5) if xs[j] >= 0.5 else (set(), 0.0)
        return set(), 0.0

    took, pay = F_takes(L)
    tot += pay + len(took)
    for j in range(2):
        if j in took:
            continue
        lowL = list(L)
        lowL[j] = True
        tk, _ = F_takes(lowL)
        tot += 3.0 if j in tk else 1.5
check(abs(tot / N - float(Radd)) < 5e-3, "Monte Carlo (numerical) %.5f vs exact %.5f" % (tot / N, float(Radd)))
print("RESULT: PASS" if OK else "RESULT: FAIL")
