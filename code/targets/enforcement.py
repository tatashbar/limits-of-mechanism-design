"""Section 4: minimum enforcement (Theorem 4.1), its example, and the post-draw paragraph.

Target model of Section 3 (types 0 and j; values a, v; retention c; r = c - a, d = v - c).
Pre-draw rescission at penalty F adds the credibility rows c q_i - p_i <= F to the linear
program of Theorem 1.1 (code/common/implementation_lp.py).

Part A  The example after the proof: n = m = 2, (a, c, v) = (1, 2, 7/2), p = 1/6, b = 1, k = 3.
        For F = 0, 1/4, 1 the formula d B_n(K, tau), tau = min{1, b/a, (b + F)/c}, gives
        1/2, 29/48, 11/12, and so does the certified optimum over all partition pairs with the
        credibility rows.
Part B  Theorem 4.1 on two parameter sets (condition (2) strict, and with equality) at caps
        b = 0, a/2, a, 3a/2, penalties F = 0, F*/2, F*, F* + 1/4 (F* = (c t - b)_+) and k = 1, 2, 3:
        the certified enforceable optimum equals d B_n(K, tau); the static optimum d B_n(K, t)
        is recovered exactly when F >= F* (for k >= 2 and b > 0).
Part C  Paragraph "If the seller observes the draw": the charge d0 1_win + lambda(b - d0 1_win),
        d0 = (c - F)_+, on 3,000 random rational cases with b + F >= c and a x <= b: mean equal
        to max(a, d0) x, every realized charge in [0, b], fulfilment weakly optimal for the seller
        after a win and after a loss, and max(a, d0) <= c (participation of a genuine target).
Exact rational arithmetic throughout (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/targets/enforcement.py
Needs numpy and scipy. About 30 seconds.
"""
import importlib.util
import math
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


ilp = _load("implementation_lp", "..", "common", "implementation_lp.py")
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def target_types(m, a, v):
    T = [tuple([Fr(a)] * m)]
    for j in range(m):
        T.append(tuple(Fr(v) if l == j else Fr(a) for l in range(m)))
    return T


def iid_prior(n, m, p0):
    p = (1 - Fr(p0)) / m
    pr = [Fr(p0)] + [p] * m
    out = {}
    for th in product(range(m + 1), repeat=n):
        v = Fr(1)
        for x in th:
            v *= pr[x]
        out[th] = v
    return out


def f_iid(z, l, p):
    return sum(math.comb(l, x) * p ** x * (1 - p) ** (l - x) * min(Fr(1), z * x) for x in range(l + 1))


def Bcal(u, K, z, m, f):
    l, e = divmod(u * K, m)
    val = (m - e) * f(z, l)
    if e:
        val += e * f(z, l + 1)
    return val


def main():
    print("Part A. The example after Theorem 4.1")
    n, m, a, c, v, p0, b = 2, 2, Fr(1), Fr(2), Fr(7, 2), Fr(2, 3), Fr(1)
    r, d = c - a, v - c
    p = (1 - p0) / m
    check(p == Fr(1, 6), "p = (1 - p0)/m = 1/6")
    types = [target_types(m, a, v)] * n
    prior = iid_prior(n, m, p0)
    for F, printed in [(Fr(0), Fr(1, 2)), (Fr(1, 4), Fr(29, 48)), (Fr(1), Fr(11, 12))]:
        tau = min(Fr(1), b / a, (b + F) / c)
        pred = d * Bcal(n, 2, tau, m, lambda z, l: f_iid(z, l, p))
        vals = ilp.certified_values(types, prior, m, c, b, 3, F=F)
        got = ilp.best(vals, 3) - m * c
        check(pred == printed and got == printed,
              "F = %s: tau = %s, formula %s, certified optimum %s, printed %s" % (F, tau, pred, got, printed))

    print("Part B. Theorem 4.1 and the least penalty F* = (c t - b)_+")
    for (a, c, v, p0) in [(Fr(1), Fr(2), Fr(7, 2), Fr(2, 3)), (Fr(1), Fr(3, 2), Fr(2), Fr(1, 2))]:
        r, d = c - a, v - c
        p = (1 - p0) / m
        assert p0 * r >= m * p * d and r >= d / 2

        def f(z, l, p=p):
            return f_iid(z, l, p)
        types = [target_types(m, a, v)] * n
        prior = iid_prior(n, m, p0)
        ok = True
        count = 0
        for b in [Fr(0), a / 2, a, 3 * a / 2]:
            t = min(Fr(1), b / a)
            Fstar = max(Fr(0), c * t - b)
            for F in sorted({Fr(0), Fstar / 2, Fstar, Fstar + Fr(1, 4)}):
                tau = min(t, (b + F) / c)
                vals = ilp.certified_values(types, prior, m, c, b, 3, F=F)
                for k in [1, 2, 3]:
                    K = min(k - 1, m)
                    got = ilp.best(vals, k) - m * c
                    pred = d * Bcal(n, K, tau, m, f)
                    ok &= got == pred
                    static = d * Bcal(n, K, t, m, f)
                    if k >= 2 and b > 0:
                        ok &= (pred == static) == (F >= Fstar)
                    count += 1
        check(ok, "(a, c, v) = (%s, %s, %s), p0 = %s: certified enforceable optimum = d B_n(K, tau) in %d cases; "
              "static optimum recovered exactly when F >= (c t - b)_+" % (a, c, v, p0, count))

    print("Part C. Post-draw rescission: the charge scheme for the simple menu")
    rng = random.Random(3)
    ok = True
    cnt = 0
    for _ in range(6000):
        a = Fr(rng.randint(1, 10), 4)
        c = a + Fr(rng.randint(1, 10), 4)
        b = Fr(rng.randint(0, 40), 4)
        F = Fr(rng.randint(0, 40), 4)
        if b + F < c:
            continue
        x = Fr(rng.randint(0, 20), 20)
        if a * x > b:
            continue
        d0 = max(Fr(0), c - F)
        ok &= d0 <= b
        pbar = max(a, d0) * x
        den = b - d0 * x
        lam = Fr(0) if den == 0 else (pbar - d0 * x) / den
        win, lose = d0 + lam * (b - d0), lam * b
        ok &= 0 <= lam <= 1 and 0 <= win <= b and 0 <= lose <= b
        ok &= x * win + (1 - x) * lose == pbar
        ok &= c - win - F <= 0
        ok &= -lose - F <= 0
        ok &= max(a, d0) <= c
        cnt += 1
        if cnt == 3000:
            break
    check(ok and cnt == 3000, "3000 random cases: mean max(a, d0) x, charges in [0, b], fulfilment weakly optimal "
                              "after a win and after a loss, max(a, d0) <= c")
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
