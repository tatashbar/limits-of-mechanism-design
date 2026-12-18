"""Section 8.2: Theorem 8.2 (full reporting with arbitrary correlation and enough goods) and the
scalar formula for two independent buyers.

Types 0 (value a on every good) or j in 1..m (value v on good j and a elsewhere); a joint law
on {0..m}^n; r = c - a, d = v - c, h = v/a, t = min(1, b/a); 0 < a < c < v, m >= n, k >= m + 1.
  (1) Direct program: with k >= m + 1 messages the optimum is that of the best direct mechanism
      with truthful reports (variables x[i][j][theta], p[i][theta]; dominance and participation
      against every opposing type profile, zero-probability profiles included; supply;
      0 <= p <= b).
  (2) The program of Theorem 8.2 (q_i(theta_-i), x_i(theta) for target buyers, a variable for each
      positive part).
  Both are solved with certified exact optima (primal and dual points with equal values) on
  73 random correlated rational laws, (n, m) = (2,2), (2,3), (3,3), zero masses in every third,
  both orders of r and d: equal in every case.
  (3) The scalar formula for n = 2 and iid symmetric types (maxima over the points
      {0, 1, 1-t, 1/2-t, h/2} in [0, 1]) equals the certified optimum on 33 instances.
  (4) Outside the theorem: with n = 3 > m = 2 the program is still an upper bound, and on ten
      random laws some gap is positive, so the bound is not attained for some laws (the largest
      gap and the number of positive gaps are printed).
Exact rational arithmetic (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/outside/full_reporting.py
Needs numpy and scipy. About 10 seconds.
"""
import importlib.util
import os
import random
from fractions import Fraction as Fr
from itertools import product


def _load(name, *rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), *rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clp = _load("certified_lp", "..", "common", "certified_lp.py")
OK = True


def check(cond, msg):
    global OK
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        OK = False


class LP:
    """Linear program with bounds lb = 0 <= x <= ub; solved by the certified solver of
    code/common/certified_lp.py (exact optimum) or in floating point (solve_float)."""

    def __init__(self):
        self.idx, self.ub, self.rows, self.obj = {}, [], [], {}

    def var(self, key, lo, hi):
        assert lo == 0
        self.idx[key] = len(self.idx)
        self.ub.append(Fr(hi))
        return self.idx[key]

    def le(self, row, rhs):
        self.rows.append((row, rhs))

    def solve_exact(self):
        lp = clp.LinearProgram()
        for _ in range(len(self.idx)):
            lp.var()
        for i, hi in enumerate(self.ub):
            lp.add_le({i: 1}, hi)
        for row, rhs in self.rows:
            lp.add_le(row, rhs)
        for k_, v_ in self.obj.items():
            lp.add_obj(k_, v_)
        return lp.certified_max()


def wvec(t, m, a, v):
    return [v if t == j else a for j in range(1, m + 1)]


def direct_lp(n, m, a, c, v, b, law):
    L = LP()
    T = list(range(m + 1))
    profs = list(product(T, repeat=n))
    for th in profs:
        for i in range(n):
            for j in range(m):
                L.var(('x', i, j, th), 0, 1)
            L.var(('p', i, th), 0, b)
    for th in profs:
        for j in range(m):
            L.le({L.idx[('x', i, j, th)]: 1 for i in range(n)}, 1)
        pr = law[th]
        if pr:
            for i in range(n):
                wi = wvec(th[i], m, a, v)
                for j in range(m):
                    k_ = L.idx[('x', i, j, th)]
                    L.obj[k_] = L.obj.get(k_, 0) + pr * (wi[j] - c)
    for i in range(n):
        for th in profs:
            wi = wvec(th[i], m, a, v)
            row = {L.idx[('x', i, j, th)]: -wi[j] for j in range(m)}
            row[L.idx[('p', i, th)]] = 1
            L.le(row, 0)  # participation
            for z in T:
                if z == th[i]:
                    continue
                dz = th[:i] + (z,) + th[i + 1:]
                row = {}
                for j in range(m):
                    row[L.idx[('x', i, j, th)]] = row.get(L.idx[('x', i, j, th)], 0) - wi[j]
                    row[L.idx[('x', i, j, dz)]] = row.get(L.idx[('x', i, j, dz)], 0) + wi[j]
                row[L.idx[('p', i, th)]] = 1
                row[L.idx[('p', i, dz)]] = -1
                L.le(row, 0)
    return L


def program_lp(n, m, a, c, v, b, law):
    r, d, h, t = c - a, v - c, v / a, min(Fr(1), b / a)
    L = LP()
    T = list(range(m + 1))
    for i in range(n):
        for rest in product(T, repeat=n - 1):
            L.var(('q', i, rest), 0, 1)
    for th in product(T, repeat=n):
        pr = law[th]
        for i in range(n):
            rest = th[:i] + th[i + 1:]
            qi = L.idx[('q', i, rest)]
            if th[i] == 0:
                L.obj[qi] = L.obj.get(qi, 0) - pr * r
            else:
                xi = L.var(('x', i, th), 0, 1)
                ei = L.var(('e', i, th), 0, 1)
                L.le({xi: 1, qi: -1}, t)            # x <= q + t
                L.le({qi: 1, xi: -h, ei: -1}, 0)    # e >= q - h x
                L.obj[xi] = L.obj.get(xi, 0) + pr * d
                L.obj[ei] = L.obj.get(ei, 0) - pr * r
        for j in range(1, m + 1):
            req = [i for i in range(n) if th[i] == j]
            if len(req) > 1:
                L.le({L.idx[('x', i, th)]: 1 for i in req}, 1)
    return L


def scalar_formula(m, a, c, v, b, p0):
    p = (1 - p0) / m
    r, d, h, t = c - a, v - c, v / a, min(Fr(1), b / a)
    s = lambda q: min(Fr(1), q + t)
    pts = [q for q in (Fr(0), Fr(1), 1 - t, Fr(1, 2) - t, h / 2) if 0 <= q <= 1]
    f1 = max(m * p * d * s(q) - p0 * r * q for q in pts)
    f2 = max((m - 1) * p * d * s(q) - p0 * r * q + p * (d * min(Fr(1, 2), q + t) - r * max(Fr(0), q - h / 2))
             for q in pts)
    return 2 * p0 * f1 + 2 * m * p * f2


def random_law(n, m, rng, zeros=False):
    profs = list(product(range(m + 1), repeat=n))
    wts = [rng.randint(0 if zeros else 1, 9) for _ in profs]
    if sum(wts) == 0:
        wts[0] = 1
    S = sum(wts)
    return {th: Fr(wt, S) for th, wt in zip(profs, wts)}


def iid_law(n, m, p0):
    p = (1 - p0) / m
    law = {}
    for th in product(range(m + 1), repeat=n):
        pr = Fr(1)
        for x in th:
            pr *= p0 if x == 0 else p
        law[th] = pr
    return law


def random_params(rng):
    a = Fr(rng.randint(1, 6), 2)
    c = a + Fr(rng.randint(1, 8), 4)
    v = c + Fr(rng.randint(1, 12), 4)
    b = Fr(rng.randint(0, 12), 4)
    return a, c, v, b


def main():
    rng = random.Random(20261218)
    print("(1)-(2) direct linear program versus the program of Theorem 8.2, random correlated laws")
    count = 0
    orders = [0, 0]
    allok = True
    for (n, m, reps) in ((2, 2, 40), (2, 3, 25), (3, 3, 8)):
        for rep in range(reps):
            a, c, v, b = random_params(rng)
            orders[0 if c - a >= v - c else 1] += 1
            law = random_law(n, m, rng, zeros=(rep % 3 == 0))
            g1 = direct_lp(n, m, a, c, v, b, law).solve_exact()
            g2 = program_lp(n, m, a, c, v, b, law).solve_exact()
            count += 1
            if g1 != g2:
                allok = False
                print("   n=%d m=%d a=%s c=%s v=%s b=%s: direct %s program %s" % (n, m, a, c, v, b, g1, g2))
    check(allok, "%d random laws with (n,m) in {(2,2): 40, (2,3): 25, (3,3): 8}, zero masses in every third: "
          "certified optimum of the direct program = certified optimum of the program of Theorem 8.2 "
          "(r >= d in %d laws, r < d in %d)" % (count, orders[0], orders[1]))

    print("(3) scalar formula for two independent symmetric buyers")
    allok = True
    for rep in range(33):
        m = rng.choice([2, 3])
        a, c, v, b = random_params(rng)
        p0 = Fr(rng.randint(1, 9), 10)
        law = iid_law(2, m, p0)
        f = scalar_formula(m, a, c, v, b, p0)
        g1 = direct_lp(2, m, a, c, v, b, law).solve_exact()
        if f != g1:
            allok = False
            print("   m=%d a=%s c=%s v=%s b=%s p0=%s: formula %s, direct %s" % (m, a, c, v, b, p0, f, g1))
    check(allok, "33 iid instances (m = 2, 3): scalar formula = certified optimum of the direct program")

    print("(4) information only: m < n, outside the theorem")
    diffs = []
    for rep in range(10):
        a, c, v, b = random_params(rng)
        law = random_law(3, 2, rng)
        g1 = direct_lp(3, 2, a, c, v, b, law).solve_exact()
        g2 = program_lp(3, 2, a, c, v, b, law).solve_exact()
        diffs.append(g2 - g1)
    check(min(diffs) >= 0 and max(diffs) > 0, "n = 3, m = 2, 10 laws: the program of Theorem 8.2 is an upper bound, "
          "not attained for some laws (program minus direct optimum: largest %.6f; positive for %d of the 10 laws)"
          % (float(max(diffs)), sum(1 for g in diffs if g > 0)))
    print("RESULT: PASS" if OK else "RESULT: FAIL")


if __name__ == '__main__':
    main()
