"""Section 7.4, "A second numerical test": the grid value 98297/545792 by 4,096 certified
linear programs.

Instance of the numerical example after Corollary 6.3: n = m = 2, a = 1, c = 2, u = 1/4,
w = 1/2 (B = c + u = 9/4, delta = u + w/2 = 1/2), p = 1/8, static cap b = 3/4 (z = 3/4), k = 5.
For a pair of cut vectors 0 = q_0 <= ... <= q_s = 1 and 0 = r_0 <= ... <= r_t = 1 the scalar
comparison program of Section 7.1 is a linear program: shares x_ij, y_ij >= 0 with
x_ij + y_ij <= 1, nondecreasing in the own index, and the cap rows (10)
    a x_1j + sum_{i >= 2} (B + w q_{i-1})(x_ij - x_{i-1,j}) <= b   for every j,
and the same for y with the cuts r; objective C_st as defined there. With N = 8 the cut
vectors with at most four intervals on the grid of multiples of 1/8 are the subsets of
{1/8, ..., 7/8} with at most three points: 64 of them, 4,096 ordered pairs. Each of the
4,096 programs is solved and its optimum certified in exact rational arithmetic (primal and
dual points with equal values; code/common/certified_lp.py).

C^N_st is the largest certified value over the pairs with at most s and t intervals;
V_00 = 0, V_s0 = V_0s = p delta z, V_st = 2p(1-p) delta z + p^2 C^N_st, and the grid gain is
the largest of V_{s1 t1} + V_{s2 t2} over the 225 count profiles (s1 + s2 <= 4, t1 + t2 <= 4,
zero counts included). Checked exactly: the grid gain 98297/545792, attained only with two
intervals for each buyer on each item, the maximizing 2 x 2 grid cuts 3/8 and 5/8 (up to
buyer reversal), the generic rounding upper bound 101495/545792 (entries raised by
p^2 (s + t - 2)(u + w)/N), and the bracket 98297/545792 < 23/128 + (10 - 3 sqrt 11)/64.

Run from the repository root:  python3 -I -B code/program/grid_certificates.py
Needs numpy, scipy and sympy. About a minute and a half.
"""
import importlib.util
import os
from fractions import Fraction as Fr
from itertools import combinations

import sympy as sp


def _load(name, *rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), *rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clp = _load("certified_lp", "..", "common", "certified_lp.py")
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


A, C, U, W, P, B_CAP = Fr(1), Fr(2), Fr(1, 4), Fr(1, 2), Fr(1, 8), Fr(3, 4)
B = C + U
DELTA = U + W / 2
Z = min(Fr(1), B_CAP / A)


def comparison_lp(qc, rc, b=B_CAP):
    """Certified optimum C of the scalar comparison program at fixed cuts (static, P(x) = a x)."""
    s, t = len(qc) - 1, len(rc) - 1
    lp = clp.LinearProgram()
    x = [[lp.var() for _ in range(t)] for _ in range(s)]
    y = [[lp.var() for _ in range(t)] for _ in range(s)]
    for i in range(s):
        for j in range(t):
            lp.add_le({x[i][j]: 1, y[i][j]: 1}, 1)
    for j in range(t):
        for i in range(1, s):
            lp.add_le({x[i - 1][j]: 1, x[i][j]: -1}, 0)
    for i in range(s):
        for j in range(1, t):
            lp.add_le({y[i][j - 1]: 1, y[i][j]: -1}, 0)
    for j in range(t):
        row = {x[0][j]: A}
        for i in range(1, s):
            th = B + W * qc[i]
            row[x[i][j]] = row.get(x[i][j], 0) + th
            row[x[i - 1][j]] = row.get(x[i - 1][j], 0) - th
        lp.add_le(row, b)
    for i in range(s):
        row = {y[i][0]: A}
        for j in range(1, t):
            th = B + W * rc[j]
            row[y[i][j]] = row.get(y[i][j], 0) + th
            row[y[i][j - 1]] = row.get(y[i][j - 1], 0) - th
        lp.add_le(row, b)
    for i in range(s):
        for j in range(t):
            pr = (qc[i + 1] - qc[i]) * (rc[j + 1] - rc[j])
            lp.add_obj(x[i][j], pr * (U + W * (qc[i + 1] + qc[i]) / 2))
            lp.add_obj(y[i][j], pr * (U + W * (rc[j + 1] + rc[j]) / 2))
    return lp.certified_max()


def main():
    N = 8
    cutsets = [()]
    for nb in range(1, 4):
        cutsets += list(combinations(range(1, N), nb))
    check(len(cutsets) == 64, "cut vectors on the grid 1/8 with at most four intervals: %d" % len(cutsets))
    val = {}
    for c1 in cutsets:
        for c2 in cutsets:
            qc = [Fr(0)] + [Fr(k, N) for k in c1] + [Fr(1)]
            rc = [Fr(0)] + [Fr(k, N) for k in c2] + [Fr(1)]
            val[c1, c2] = comparison_lp(qc, rc)
    check(len(val) == 4096, "certified linear programs (exact primal and dual points with equal values): %d" % len(val))
    CN = {}
    for s1 in range(1, 5):
        for s2 in range(1, 5):
            CN[s1, s2] = max(v for (c1, c2), v in val.items() if len(c1) <= s1 - 1 and len(c2) <= s2 - 1)
    print("   C^N_st (s, t = 1..4):")
    for s1 in range(1, 5):
        print("     ", [str(CN[s1, s2]) for s2 in range(1, 5)])

    def V(s1, s2, extra=Fr(0)):
        if s1 == 0 and s2 == 0:
            return Fr(0)
        if s1 == 0 or s2 == 0:
            return P * DELTA * Z
        return 2 * P * (1 - P) * DELTA * Z + P * P * (CN[s1, s2] + extra * (s1 + s2 - 2))
    profiles = [(x1, x2) for x1 in range(5) for x2 in range(5) if x1 + x2 <= 4]
    check(len(profiles) == 15 and len(profiles) ** 2 == 225, "15 count vectors per buyer, 225 count profiles")
    gains = {(P1, P2): V(P1[0], P2[0]) + V(P1[1], P2[1]) for P1 in profiles for P2 in profiles}
    best = max(gains.values())
    args = sorted(k for k, g in gains.items() if g == best)
    err = (U + W) / N
    bestU = max(V(P1[0], P2[0], err) + V(P1[1], P2[1], err) for P1 in profiles for P2 in profiles)
    print("   grid gain %s = %.15f, attained at count profiles %s" % (best, float(best), args))
    check(best == Fr(98297, 545792), "grid gain = 98297/545792 exactly")
    check(args == [((2, 2), (2, 2))], "attained only with two intervals for each buyer on each item")
    pairs22 = sorted((c1, c2) for (c1, c2), v in val.items() if len(c1) == 1 and len(c2) == 1 and v == CN[2, 2])
    check(pairs22 == [((3,), (5,)), ((5,), (3,))],
          "maximizing 2 x 2 grid cuts: 3/8 and 5/8 up to buyer reversal (C^N_22 = %s)" % CN[2, 2])
    check(bestU == Fr(101495, 545792), "generic rounding upper bound = %s = 101495/545792" % bestU)
    upper = sp.Rational(23, 128) + (10 - 3 * sp.sqrt(11)) / 64
    check(bool(upper > sp.Rational(98297, 545792)) and bool(upper < sp.Rational(101495, 545792)),
          "98297/545792 < 23/128 + (10 - 3 sqrt 11)/64 = %s < 101495/545792" % sp.N(upper, 15))
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
