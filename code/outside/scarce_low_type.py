"""Section 8.1: Proposition 8.1 (a scarce low type, b >= a) and the example "An increase
followed by a decrease".

Target model of Section 3 (type 0 worth a on every good; type j worth v on good j and a
elsewhere; retention c); independent buyers, P(0) = p0, P(j) = p = (1 - p0)/m; Proposition 8.1
assumes r = c - a >= d = v - c > 0 and b >= a.

Part A   Every printed number of the example (n = 2, m = 3, (a, c, v) = (1, 2, 3), p0 = 1/10,
         p = 3/10): g = 1/2; G = 0, 0.60, 1.39, 1.53 for k = 1..4; F(1) = 0.44, F(0) = 0.51;
         the gains 0.60, 0.79, 0.14; 0.9 x 1.39 = 1.251, 0.651, 0.279; the imitation gain 0.1.
Part B   The relaxed problem of the proof (incentive constraints dropped, best reporting
         partition, each item to the highest positive conditional score): its maximum over all
         partition pairs (n = 2; seven parameter sets, including p0 = 0 and g = 0) and partition
         triples (n = 3; three parameter sets) equals the formula of Proposition 8.1.
Part C   The full problem for the example: the certified optimum over all 225 partition pairs
         (the linear program of Theorem 1.1, each optimum certified exactly by primal and dual
         points) equals the formula at b = 1 for k = 1..4; at b = 9/10 the exact values are
         G(0.9, k) = 0, 29/50, 689/500, 151/100 for k = 1..4 (so the gains are 0.58, 0.798, 0.132),
         within the bounds printed in the text.
Exact rational arithmetic (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/outside/scarce_low_type.py
Needs numpy and scipy. About 30 seconds.
"""
import importlib.util
import os
from fractions import Fraction as Fr
from itertools import product


def _load(name, *rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), *rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ilp = _load("implementation_lp", "..", "common", "implementation_lp.py")
OK = True


def check(cond, msg):
    global OK
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        OK = False


# ---------------------------------------------------------------- formula
def balanced(N, m):
    q, e = divmod(N, m)
    return [q + 1] * e + [q] * (m - e)


def formula(n, m, k, a, c, v, p0):
    p = (1 - p0) / m
    r, d = c - a, v - c
    g = max(Fr(0), (p * d - p0 * r) / (p + p0))

    def pw(base, e):
        return Fr(1) if e == 0 else base ** e

    D = lambda z: d * (1 - pw(1 - p, z))
    F = lambda z: d - (d - g) * pw(1 - p, n - z) - g * pw(1 - p, n - z) * pw(1 - p - p0, z)
    if k < m:
        return sum(D(z) for z in balanced(n * (k - 1), m)), D, F, g
    if k == m:
        return sum(F(z) for z in balanced(n, m)), D, F, g
    return m * D(n), D, F, g


# ---------------------------------------------------------------- partitions
def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


def partitions_at_most(m, k):
    return [P for P in set_partitions(list(range(m + 1))) if len(P) <= k]


# ---------------------------------------------------------------- part B: relaxed problem
def relaxed_value(parts, m, a, c, v, p0):
    """Expected sum over goods of max(0, best conditional score); buyers independent."""
    p = (1 - p0) / m
    prob = lambda t: p0 if t == 0 else p
    val = lambda t, j: (v if t == j else a) - c
    # per buyer: list of (cell probability, score vector over goods)
    cells = []
    for P in parts:
        lst = []
        for cell in P:
            pc = sum(prob(t) for t in cell)
            if pc == 0:
                continue
            sc = [sum(prob(t) * val(t, j) for t in cell) / pc for j in range(1, m + 1)]
            lst.append((pc, sc))
        cells.append(lst)
    total = Fr(0)
    for combo in product(*cells):
        pr = Fr(1)
        for pc, _ in combo:
            pr *= pc
        for j in range(m):
            total += pr * max([Fr(0)] + [sc[j] for _, sc in combo])
    return total


def main():
    # ------------------------------------------------------------ Part A
    print("Part A: the example n=2, m=3, (a,c,v)=(1,2,3), p0=1/10, p=3/10")
    a, c, v, p0 = Fr(1), Fr(2), Fr(3), Fr(1, 10)
    n, m = 2, 3
    Gs = []
    for k in range(1, 5):
        G, D, F, g = formula(n, m, k, a, c, v, p0)
        Gs.append(G)
    check(g == Fr(1, 2), "g = 1/2")
    check(Gs == [0, Fr(60, 100), Fr(139, 100), Fr(153, 100)], "G(b,k), k=1..4 = 0, 0.60, 1.39, 1.53 (exact) for b >= 1")
    check(F(1) == Fr(44, 100) and F(0) == Fr(51, 100), "F(1) = 0.44, F(0) = 0.51, 2F(1)+F(0) = 1.39")
    check([Gs[1] - Gs[0], Gs[2] - Gs[1], Gs[3] - Gs[2]] == [Fr(60, 100), Fr(79, 100), Fr(14, 100)],
          "successive gains 0.60, 0.79, 0.14")
    s = Fr(9, 10)
    check(s * Gs[2] == Fr(1251, 1000), "scaled three-message value 0.9 * 1.39 = 1.251")
    check(s * Gs[2] - Gs[1] == Fr(651, 1000) and Gs[3] - s * Gs[2] == Fr(279, 1000),
          "middle gain >= 0.651, final gain <= 0.279")
    check(a - s == Fr(1, 10), "low type imitating a sole target at b=0.9 gains a - 0.9 = 0.1")

    # ------------------------------------------------------------ Part B
    print("Part B: relaxed upper bound (no incentives) by brute force, n=2")
    cases = [
        (3, Fr(1), Fr(2), Fr(3), Fr(1, 10)),     # the example
        (2, Fr(1), Fr(2), Fr(3), Fr(1, 10)),
        (3, Fr(1), Fr(3), Fr(4), Fr(1, 2)),      # r = 2 > d = 1, g = 0 case
        (3, Fr(1), Fr(3), Fr(9, 2), Fr(1, 20)),  # r = 2, d = 3/2
        (2, Fr(1, 2), Fr(2), Fr(3), Fr(0)),      # p0 = 0
        (3, Fr(1), Fr(5, 2), Fr(7, 2), Fr(2, 7)),
        (2, Fr(1), Fr(2), Fr(5, 2), Fr(3, 4)),
    ]
    for (m_, a_, c_, v_, p0_) in cases:
        assert c_ - a_ >= v_ - c_ > 0
        for k in range(1, m_ + 2):
            parts = partitions_at_most(m_, k)
            best = max(relaxed_value([P1, P2], m_, a_, c_, v_, p0_) for P1 in parts for P2 in parts)
            G = formula(2, m_, k, a_, c_, v_, p0_)[0]
            check(best == G, "m=%d a=%s c=%s v=%s p0=%s k=%d: relaxed max %s = formula %s"
                  % (m_, a_, c_, v_, p0_, k, best, G))

    print("Part B2: relaxed upper bound by brute force, n=3")
    for (m_, a_, c_, v_, p0_) in [(3, Fr(1), Fr(2), Fr(3), Fr(1, 10)), (2, Fr(1), Fr(3), Fr(4), Fr(1, 5)),
                                  (3, Fr(1), Fr(3), Fr(9, 2), Fr(1, 20))]:
        for k in range(1, m_ + 2):
            parts = partitions_at_most(m_, k)
            best = max(relaxed_value([P1, P2, P3], m_, a_, c_, v_, p0_)
                       for P1 in parts for P2 in parts for P3 in parts)
            G = formula(3, m_, k, a_, c_, v_, p0_)[0]
            check(best == G, "n=3 m=%d a=%s c=%s v=%s p0=%s k=%d: relaxed max %s = formula %s"
                  % (m_, a_, c_, v_, p0_, k, best, G))

    # ------------------------------------------------------------ Part C
    print("Part C: the certified optimum over all partition pairs (Theorem 1.1) for the example")
    a, c, v, p0, m = Fr(1), Fr(2), Fr(3), Fr(1, 10), 3
    p = (1 - p0) / m
    types = [[tuple([a] * m)] + [tuple(v if l == j else a for l in range(m)) for j in range(m)]] * 2
    prior = {}
    for th in product(range(m + 1), repeat=2):
        pr = Fr(1)
        for t_ in th:
            pr *= p0 if t_ == 0 else p
        prior[th] = pr
    exact = {}
    for b in (Fr(1), Fr(9, 10)):
        vals = ilp.certified_values(types, prior, m, c, b, 4)
        exact[b] = [ilp.best(vals, k) - m * c for k in range(1, 5)]
        print("   b = %s: certified optimum gain for k = 1..4: %s (%d certified programs)"
              % (b, [str(x) for x in exact[b]], len(vals)))
    check(exact[Fr(1)] == [formula(2, m, k, a, c, v, p0)[0] for k in range(1, 5)],
          "b = 1: certified optimum = Proposition 8.1 for k = 1..4 (0, 3/5, 139/100, 153/100)")
    e9 = exact[Fr(9, 10)]
    check(e9 == [Fr(0), Fr(29, 50), Fr(689, 500), Fr(151, 100)],
          "b = 9/10: exact values G(0.9, k) = 0, 29/50, 689/500, 151/100 for k = 1..4")
    check(e9[2] >= Fr(1251, 1000), "b = 0.9: G(0.9, 3) = 1.378 >= 1.251 (the thinning bound)")
    check(e9[1] <= Fr(60, 100) and e9[3] <= Fr(153, 100), "b = 0.9: G(0.9, 2) <= 0.60 and G(0.9, 4) <= 1.53")
    check(e9[3] < Fr(153, 100), "b = 0.9: first best 1.53 is not attained at k = 4")
    check(e9[2] - e9[1] == Fr(399, 500) and e9[3] - e9[2] == Fr(66, 500) and e9[1] - e9[0] == Fr(29, 50),
          "b = 0.9: successive gains 0.58, 0.798, 0.132 (an increase followed by a decrease)")
    print("RESULT: PASS" if OK else "RESULT: FAIL")


if __name__ == '__main__':
    main()
