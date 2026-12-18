"""Section 5.1: correlated (exchangeable) participation in the target model.

Two buyers, two goods, (a, c, v) = (1, 2, 7/2) (r = 1, d = 3/2, r/(r + d) = 2/5). Activity is a
mixture, with equal weights, of independent activity with probability 1/4 and with
probability 1/3 (both at most r/(r + d)); an active buyer targets each good with equal
probability. Checked:
  - the conditional condition p0' r >= (1 - p0') d holds given every opposing type;
  - for caps b = 0, 1/3, 1/2, 1, 2 and k = 1..4, the certified optimum over all partition pairs
    (the linear program of Theorem 1.1) equals d B_n(K, t) with the exchangeable
    f_z(l) = E min{1, z (number of the first l buyers targeting a fixed good)};
  - with pre-draw rescission at F = 0 and 1/2 and k = 3 it equals d B_n(2, tau);
  - first best excess m d f_1(n), computed directly.
Exact rational arithmetic (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/continuous/correlated_participation.py
Needs numpy and scipy. About 10 seconds.
"""
import importlib.util
import math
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
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def Bcal(u, K, z, m, f):
    l, e = divmod(u * K, m)
    val = (m - e) * f(z, l)
    if e:
        val += e * f(z, l + 1)
    return val


def main():
    n, m, a, c, v = 2, 2, Fr(1), Fr(2), Fr(7, 2)
    r, d = c - a, v - c
    alphas = [(Fr(1, 2), Fr(1, 4)), (Fr(1, 2), Fr(1, 3))]
    check(all(al <= r / (r + d) for _, al in alphas), "activity probabilities 1/4, 1/3 <= r/(r + d) = %s" % (r / (r + d)))
    prior = {}
    for th in product(range(m + 1), repeat=n):
        tot = Fr(0)
        for wgt, al in alphas:
            pr = wgt
            for x in th:
                pr *= (1 - al) if x == 0 else al / m
            tot += pr
        prior[th] = tot
    okc = True
    for opp in range(m + 1):
        num = sum(v_ for th, v_ in prior.items() if th[1] == opp and th[0] == 0)
        den = sum(v_ for th, v_ in prior.items() if th[1] == opp)
        p0c = num / den
        okc &= p0c * r >= (1 - p0c) * d
    check(okc and r >= d / 2, "p0' r >= (1 - p0') d given every opposing type, and r >= d/2")

    def f_ex(z, l):
        tot = Fr(0)
        for wgt, al in alphas:
            pj = al / m
            tot += wgt * sum(math.comb(l, x) * pj ** x * (1 - pj) ** (l - x) * min(Fr(1), z * x) for x in range(l + 1))
        return tot
    types = [[tuple([a] * m)] + [tuple(v if l == j else a for l in range(m)) for j in range(m)]] * n
    ok = True
    for b in [Fr(0), Fr(1, 3), Fr(1, 2), Fr(1), Fr(2)]:
        t = min(Fr(1), b / a)
        vals = ilp.certified_values(types, prior, m, c, b, 4)
        for k in [1, 2, 3, 4]:
            K = min(k - 1, m)
            ok &= ilp.best(vals, k) - m * c == d * Bcal(n, K, t, m, f_ex)
    check(ok, "static: certified optimum = d B_n(K, t) with the exchangeable f, b in {0, 1/3, 1/2, 1, 2}, k = 1..4")
    ok = True
    for b in [Fr(0), Fr(1, 3), Fr(1, 2), Fr(1), Fr(2)]:
        t = min(Fr(1), b / a)
        for F in [Fr(0), Fr(1, 2)]:
            tau = min(t, (b + F) / c)
            vals = ilp.certified_values(types, prior, m, c, b, 3, F=F)
            ok &= ilp.best(vals, 3) - m * c == d * Bcal(n, 2, tau, m, f_ex)
    check(ok, "pre-draw rescission, F in {0, 1/2}, k = 3: certified optimum = d B_n(2, tau)")
    fb = sum(v_ * sum(max([c] + [types[i][th[i]][j] for i in range(n)]) - c for j in range(m)) for th, v_ in prior.items())
    check(fb == m * d * f_ex(Fr(1), n), "first-best excess = m d f_1(n) = %s" % fb)
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
