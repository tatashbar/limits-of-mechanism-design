"""Section 3: the sharp joint frontier in the target model (Theorem 3.1) and Sections 3.2, 3.3.

Types: 0, worth a on every good, or j, worth v on good j and a elsewhere; retention value c;
r = c - a, d = v - c; independent buyers with P(0) = p0, P(j) = p = (1 - p0)/m.
f_z(l) = E min{1, z Bin(l, p)} and B_u(K, z) = (m - e) f_z(l) + e f_z(l + 1), u K = m l + e.

Part A  Theorem 3.1: on five instances meeting condition (2) (two of them at its boundary: the
        mass condition with equality, and r = d/2 together with mass equality), the optimum
        over ALL partition profiles (the linear program of Theorem 1.1 for every profile,
        each certified exactly) equals d B_n(K, t), K = min(k - 1, m), t = min(1, b/a), at caps
        b = 0, a/3, a/2, a, 2a and k = 1 .. m + 2 (k = 1 .. m + 1 for n = 2, m = 3).
Part B  Section 3.2: I(1/2) = p(5q^4 - 10q^9) = 108945/524288 > 0 for m = 2, n = 10, k = 2,
        p = 1/4; f_{1/2}(l) = 1 - q^l - l p q^(l-1)/2; I < 0 at 0 and at small t; I linear
        between the breakpoints 1/j (the values at the breakpoints are in data/frontiers.csv,
        written by code/figures/frontiers.py); and, on 300 random parameter sets, the loss
        regions: maximal exactly for k = 1 or b = 0, zero exactly for k >= m + 1 and b >= a,
        joint loss above each single loss for 0 < K < m, 0 < t < 1.
Part C  Section 3.3: the mass condition is needed (an instance with p0 r < m p d where the
        certified optimum at b = 0, k = m is at least m p d - p0 r > 0); the cutoff 1/2 is
        sharp (exact enumeration of the pooled rule with lambda = r/d = 1/10, p = 1/22: it is
        dominant and beats the Theorem 3.1 value from L = 3 buyers per item on, n = 7 and 9;
        (1 - p)^L < 2 - 1/(1 - lambda) first holds at L = 3); and "An exact alternative for any
        positive ratio" equals the certified optimum over all partition profiles on six
        instances (r/d = 1/10 and 1/3, binding and slack caps).
Exact rational arithmetic throughout (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/targets/joint_frontier.py
Needs numpy and scipy. About a minute.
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
clp = ilp.clp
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


def part_A():
    print("Part A. Theorem 3.1 against the certified optimum over all partition profiles")
    instances = [
        (2, 2, Fr(1), Fr(2), Fr(7, 2), Fr(2, 3)),
        (2, 2, Fr(1), Fr(3, 2), Fr(2), Fr(1, 2)),        # mass condition with equality
        (2, 2, Fr(1), Fr(2), Fr(4), Fr(2, 3)),           # r = d/2 and mass condition with equality
        (3, 2, Fr(1), Fr(2), Fr(7, 2), Fr(2, 3)),
        (2, 3, Fr(1), Fr(2), Fr(5, 2), Fr(1, 2)),
    ]
    for (n, m, a, c, v, p0) in instances:
        r, d = c - a, v - c
        p = (1 - p0) / m
        assert p0 * r >= m * p * d and r >= d / 2
        types = [target_types(m, a, v)] * n
        prior = iid_prior(n, m, p0)
        caps = [Fr(0), a / 3, a / 2, a, 2 * a]
        kmax = m + 2 if (n, m) != (2, 3) else m + 1
        allok = True
        for b in caps:
            t = min(Fr(1), b / a)
            vals = ilp.certified_values(types, prior, m, c, b, kmax)
            for k in range(1, kmax + 1):
                K = min(k - 1, m)
                got = ilp.best(vals, k) - m * c
                pred = d * Bcal(n, K, t, m, lambda z, l: f_iid(z, l, p))
                if got != pred:
                    allok = False
                    print("   n = %d, m = %d, b = %s, k = %d: certified gain %s, formula %s" % (n, m, b, k, got, pred))
        check(allok, "n = %d, m = %d, (a, c, v) = (%s, %s, %s), p0 = %s (p0 r %s m p d, r %s d/2): caps %s, "
              "k = 1..%d: certified optimum gain = d B_n(K, t)"
              % (n, m, a, c, v, p0, "=" if p0 * r == m * p * d else ">", "=" if r == d / 2 else ">",
                 [str(x) for x in caps], kmax))


def part_B():
    print("Part B. Section 3.2")
    m, n, K, p = 2, 10, 1, Fr(1, 4)
    q = 1 - p

    def f(z, l):
        return f_iid(z, l, p)

    def I(t):
        return m * f(t, n) - Bcal(n, K, t, m, f) - (m * f(Fr(1), n) - Bcal(n, K, Fr(1), m, f))
    Ihalf = I(Fr(1, 2))
    print("   I(1/2) = %s = %.6f" % (Ihalf, float(Ihalf)))
    check(Ihalf == p * (5 * q ** 4 - 10 * q ** 9) and Ihalf == Fr(108945, 524288) and Ihalf > 0,
          "I(1/2) = p(5q^4 - 10q^9) = 108945/524288 > 0")
    check(all(f(Fr(1, 2), l) == 1 - q ** l - l * p * q ** (l - 1) / 2 for l in range(1, 12)),
          "f_{1/2}(l) = 1 - q^l - l p q^(l-1)/2 for l = 1..11")
    check(I(Fr(0)) < 0 and I(Fr(1, 100)) < 0 and I(Fr(1, 20)) < 0, "I(0), I(1/100), I(1/20) < 0")
    bps = sorted(set([Fr(0), Fr(1)] + [Fr(1, j) for j in range(1, 11)]))
    lin = all(I(x + (y - x) * Fr(i, 7)) == I(x) + (I(y) - I(x)) * Fr(i, 7) for x, y in zip(bps, bps[1:]) for i in range(8))
    check(lin, "I is linear between consecutive breakpoints 0, 1/10, 1/9, ..., 1/2, 1 (eight points per segment)")
    rng = random.Random(7)
    ok = True
    for _ in range(300):
        m = rng.randint(2, 4)
        n = rng.randint(2, 5)
        p = Fr(rng.randint(1, 9), 10 * m)

        def f(z, l, p=p):
            return f_iid(z, l, p)
        for k in range(1, m + 3):
            K = min(k - 1, m)
            for t in [Fr(0), Fr(1, 3), Fr(1, 2), Fr(1)]:
                G = Bcal(n, K, t, m, f)
                full = m * (1 - (1 - p) ** n)
                ok &= (G == 0) == (K == 0 or t == 0)
                ok &= (G == full) == (K == m and t == 1)
                if 0 < K < m and 0 < t < 1:
                    ok &= full - G > full - Bcal(n, m, t, m, f)
                    ok &= full - G > full - Bcal(n, K, Fr(1), m, f)
    check(ok, "300 random (n, m, p), all k <= m + 2, t in {0, 1/3, 1/2, 1}: loss maximal iff k = 1 or b = 0, "
              "zero iff k >= m + 1 and b >= a, joint loss > each single loss for 0 < K < m, 0 < t < 1")


def pooled_rule(L, a, c, v, p):
    """2L + 1 buyers, two items: L buyers may request item 1, L item 2 (served first), the last
    buyer pools both targets into a request for any available item; winners pay a."""
    n = 2 * L + 1
    r, d = c - a, v - c
    p0 = 1 - 2 * p
    pr = [p0, p, p]

    def outcome(req):
        alloc = {}
        avail = {1: True, 2: True}
        for i in range(2 * L):
            item = 1 if i < L else 2
            if req[i] and avail[item]:
                alloc[i] = item
                avail[item] = False
        if req[-1]:
            for item in (1, 2):
                if avail[item]:
                    alloc[n - 1] = item
                    avail[item] = False
                    break
        return alloc
    total = Fr(0)
    for th in product(range(3), repeat=n):
        w = Fr(1)
        for x in th:
            w *= pr[x]
        req = [int(th[i] == (1 if i < L else 2)) for i in range(2 * L)] + [int(th[-1] != 0)]
        g = Fr(0)
        for i, item in outcome(req).items():
            g += (v - c) if th[i] == item else -r
        total += w * g
    ok = True
    for i in [0, n - 1]:
        for opp in product([0, 1], repeat=n - 1):
            for typ in range(3):
                def util(msg):
                    req = list(opp)
                    req.insert(i, msg)
                    al = outcome(req)
                    if i not in al:
                        return Fr(0)
                    return (v if typ == al[i] else a) - a
                truth = int(typ == 1) if i < L else int(typ != 0)
                ok &= util(truth) >= max(util(0), util(1), 0)
    return total, ok


def alternative(n, m, a, c, v, p0, b, k):
    """The exact alternative of Section 3.3: lists of at most k - 1 disjoint groups per buyer."""
    r, d = c - a, v - c
    p = (1 - p0) / m
    goods = list(range(m))

    def set_partitions(items):
        if not items:
            yield []
            return
        first, rest = items[0], items[1:]
        for sp in set_partitions(rest):
            yield [[first]] + sp
            for i in range(len(sp)):
                yield sp[:i] + [[first] + sp[i]] + sp[i + 1:]
    lists = set()
    for mask in range(1 << m):
        sub = [g for g in goods if mask >> g & 1]
        for sp in set_partitions(sub):
            if len(sp) <= k - 1:
                lists.add(tuple(sorted(tuple(sorted(g)) for g in sp)))
    lists = sorted(lists)

    def lp_value(groups):
        edges = [(i, j) for i, A in enumerate(groups) if A for j in A]
        if not edges:
            return Fr(0)
        lp = clp.LinearProgram()
        xs = [lp.var() for _ in edges]
        for e, (i, j) in enumerate(edges):
            hh = len(groups[i])
            lp.add_obj(xs[e], max(Fr(0), d - (hh - 1) * r) / hh)
        for j in goods:
            row = {xs[e]: 1 for e, (i, jj) in enumerate(edges) if jj == j}
            if row:
                lp.add_le(row, 1)
        for i, A in enumerate(groups):
            if A:
                lp.add_le({xs[e]: 1 for e, (ii, jj) in enumerate(edges) if ii == i}, min(Fr(len(A)), Fr(b) / a))
        return lp.certified_max()
    memo = {}
    best = None
    for Ls in product(lists, repeat=n):
        tot = Fr(0)
        opts = [[(None, 1 - sum(p * len(A) for A in Ls[i]))] + [(A, p * len(A)) for A in Ls[i]] for i in range(n)]
        for combo in product(*opts):
            pr = Fr(1)
            for (_, q_) in combo:
                pr *= q_
            if pr == 0:
                continue
            key = tuple(A for (A, _) in combo)
            if key not in memo:
                memo[key] = lp_value(key)
            tot += pr * memo[key]
        if best is None or tot > best:
            best = tot
    return best


def part_C():
    print("Part C. Section 3.3")
    n, m, a, c, v, p0 = 2, 2, Fr(1), Fr(2), Fr(4), Fr(1, 5)
    r, d = c - a, v - c
    p = (1 - p0) / m
    assert p0 * r < m * p * d
    vals = ilp.certified_values([target_types(m, a, v)] * n, iid_prior(n, m, p0), m, c, Fr(0), m)
    gain = ilp.best(vals, m) - m * c
    print("   (a, c, v) = (1, 2, 4), p0 = 1/5: p0 r = %s < m p d = %s; certified optimum gain at b = 0, k = m: %s"
          % (p0 * r, m * p * d, gain))
    check(gain >= m * p * d - p0 * r > 0, "mass condition needed: gain %s >= m p d - p0 r = %s > 0 "
          "(Theorem 3.1 would give 0)" % (gain, m * p * d - p0 * r))

    a, c, v = Fr(1), Fr(2), Fr(12)                    # r = 1, d = 10, lambda = 1/10
    r, d = c - a, v - c
    p = Fr(1, 22)                                     # mass condition p0 r >= 2 p d with equality
    lam = r / d
    assert (1 - 2 * p) * r == 2 * p * d
    first_L = None
    for L in [1, 2, 3, 4]:
        n = 2 * L + 1
        G, ok = pooled_rule(L, a, c, v, p)
        formula = d * Bcal(n, 1, Fr(1), 2, lambda z, l: f_iid(z, l, p))
        q = (1 - p) ** L
        pred = d * 2 * f_iid(Fr(1), L, p) + p * (d - r) * (2 * q - q * q)
        cond = q < 2 - 1 / (1 - lam)
        if cond and first_L is None:
            first_L = L
        print("   L = %d (n = %d): pooled rule gain %.6f, Theorem 3.1 value %.6f, (1-p)^L < 2 - 1/(1-lambda): %s"
              % (L, n, float(G), float(formula), cond))
        check(G == pred and ok, "L = %d: pooled rule dominant, gain = 2 d f_1(L) + p(d - r)(2q - q^2) exactly" % L)
        check((G > formula) == (L >= 3), "L = %d: pooled rule beats the Theorem 3.1 value exactly when L >= 3" % L)
    check(first_L == 3, "(1 - p)^L < 2 - 1/(1 - lambda) first holds at L = 3")

    for (n, m, a, c, v, p0, b, k) in [(2, 2, Fr(1), Fr(2), Fr(12), Fr(10, 11), Fr(1), 2),
                                      (2, 2, Fr(1), Fr(2), Fr(12), Fr(10, 11), Fr(1), 3),
                                      (2, 2, Fr(1), Fr(2), Fr(5), Fr(4, 5), Fr(1, 2), 2),
                                      (2, 2, Fr(1), Fr(2), Fr(5), Fr(4, 5), Fr(3, 2), 2),
                                      (3, 2, Fr(1), Fr(2), Fr(5), Fr(4, 5), Fr(1), 2),
                                      (2, 3, Fr(1), Fr(2), Fr(5), Fr(4, 5), Fr(2), 2)]:
        r, d = c - a, v - c
        p = (1 - p0) / m
        assert p0 * r >= m * p * d
        vals = ilp.certified_values([target_types(m, a, v)] * n, iid_prior(n, m, p0), m, c, b, k)
        got = ilp.best(vals, k) - m * c
        alt = alternative(n, m, a, c, v, p0, b, k)
        check(got == alt, "exact alternative, r/d = %s, n = %d, m = %d, b = %s, k = %d: certified optimum gain %s "
              "= alternative %s" % (r / d, n, m, b, k, got, alt))


def main():
    part_A()
    part_B()
    part_C()
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
