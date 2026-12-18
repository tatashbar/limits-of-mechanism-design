"""The finite implementation test of Theorem 1.1 as a linear program (used by several programs).

For finite type sets and FIXED reporting partitions (one cell label per type, at most k
labels per buyer) the best mechanism is a linear program. Variables at every message
profile s: the expected allocation x[s, i, j] of good j to buyer i and the expected charge
p[s, i] of buyer i, all >= 0. Rows:
  supply         sum_i x[s, i, j] <= 1                 (m rows per profile),
  cap            p[s, i] <= b                          (n rows per profile),
  participation  w_i . x_i(s_i, u) - p_i(s_i, u) >= 0  (one row per type and opposing profile u),
  deviations     w_i . x_i(s_i, u) - p_i(s_i, u) >= w_i . x_i(z, u) - p_i(z, u)
                 (one row per type, opposing profile u and other own message z),
  credibility    c q_i(s) - p_i(s) <= F                (optional; pre-draw rescission at
                 penalty F, Theorem 4.1; n rows per profile).
Objective: expected raw surplus  m c + E sum_{i,j} (w_ij - c) x_ij(s).
Optimizing over all partition tuples gives the optimum over all mechanisms (Theorem 1.1;
pure reporting, which by the paragraph on mixed reporting loses nothing).

Other programs load this file with importlib from code/common/implementation_lp.py; it in
turn loads code/common/certified_lp.py. Run alone it solves one small instance by hand-checked
numbers.

Run from the repository root:  python3 -I -B code/common/implementation_lp.py
Needs numpy and scipy.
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


clp = _load("certified_lp", "certified_lp.py")


def partitions(T, k):
    """Partitions of range(T) into at most k cells; labels in order of first appearance."""
    out = []

    def rec(prefix, mx):
        if len(prefix) == T:
            out.append(tuple(prefix))
            return
        for lab in range(min(mx + 2, k)):
            rec(prefix + [lab], max(mx, lab))
    rec([], -1)
    return out


def implementation_lp(types, prior, parts, m, c, b, F=None):
    """types[i]: list of value vectors of buyer i; prior: dict type-index profile -> probability;
    parts[i]: cell label of each type of buyer i. Returns (LinearProgram, constant m c)."""
    n = len(types)
    msgs = [sorted(set(pt)) for pt in parts]
    profiles = list(product(*msgs))
    lp = clp.LinearProgram()
    X, P = {}, {}
    for s in profiles:
        for i in range(n):
            for j in range(m):
                X[s, i, j] = lp.var()
            P[s, i] = lp.var()
    for s in profiles:
        for j in range(m):
            lp.add_le({X[s, i, j]: 1 for i in range(n)}, 1)
        for i in range(n):
            lp.add_le({P[s, i]: 1}, b)
            if F is not None:
                row = {X[s, i, j]: c for j in range(m)}
                row[P[s, i]] = -1
                lp.add_le(row, F)
    for i in range(n):
        others = [msgs[l] for l in range(n) if l != i]
        for ti, w in enumerate(types[i]):
            own = parts[i][ti]
            for u in product(*others):
                def prof(si):
                    lst = list(u)
                    lst.insert(i, si)
                    return tuple(lst)
                so = prof(own)
                row = {X[so, i, j]: -w[j] for j in range(m)}
                row[P[so, i]] = 1
                lp.add_le(row, 0)
                for z in msgs[i]:
                    if z == own:
                        continue
                    sz = prof(z)
                    row = {}
                    for j in range(m):
                        row[X[so, i, j]] = row.get(X[so, i, j], 0) - w[j]
                        row[X[sz, i, j]] = row.get(X[sz, i, j], 0) + w[j]
                    row[P[so, i]] = 1
                    row[P[sz, i]] = -1
                    lp.add_le(row, 0)
    for th, pr in prior.items():
        if pr == 0:
            continue
        s = tuple(parts[i][th[i]] for i in range(n))
        for i in range(n):
            w = types[i][th[i]]
            for j in range(m):
                lp.add_obj(X[s, i, j], pr * (w[j] - c))
    return lp, m * c


def certified_values(types, prior, m, c, b, kmax, F=None):
    """Certified optimum of every partition tuple with at most kmax cells per buyer.
    Returns dict parts-tuple -> exact value (raw surplus including m c)."""
    n = len(types)
    P = [partitions(len(types[i]), kmax) for i in range(n)]
    out = {}
    for parts in product(*P):
        lp, const = implementation_lp(types, prior, list(parts), m, c, b, F)
        out[parts] = lp.certified_max() + const
    return out


def best(values, k):
    """Largest value over the partition tuples with at most k cells for every buyer."""
    return max(v for parts, v in values.items() if all(len(set(pt)) <= k for pt in parts))


def _selftest():
    ok = True
    # One buyer, one good, values 1/2 and 1 with probability 1/2 each, no retention, cap 1/4.
    # Two messages: the high type takes the good with probability x at price p, the low type
    # gets y at price q. Best: low type gets the good for free (x = y = 1): surplus 3/4.
    types = [[(Fr(1, 2),), (Fr(1),)]]
    prior = {(0,): Fr(1, 2), (1,): Fr(1, 2)}
    vals = certified_values(types, prior, 1, 0, Fr(1, 4), 2)
    print("one buyer, one good, no retention: optimum", best(vals, 1), "with one message and",
          best(vals, 2), "with two (expected 3/4 and 3/4)")
    ok &= best(vals, 1) == Fr(3, 4) and best(vals, 2) == Fr(3, 4)
    # With retention value c = 3/4 the low type should not get the good. One message: give
    # nothing (value 3/4) or give to all (value 1/2 + 1/2 ... surplus E[w] = 3/4): both 3/4.
    # Two messages at cap 1/4: the high type buys probability x at price 3/4 x? The low type's
    # deviation gain x/2 - p <= 0 needs p >= x/2, so x <= 1/2 at the cap 1/4: surplus
    # 3/4 + (1/2)(1 - 3/4)(1/2) = 13/16.
    vals = certified_values(types, prior, 1, Fr(3, 4), Fr(1, 4), 2)
    print("with retention 3/4: optimum", best(vals, 1), "and", best(vals, 2), "(expected 3/4 and 13/16)")
    ok &= best(vals, 1) == Fr(3, 4) and best(vals, 2) == Fr(13, 16)
    # Credibility row at penalty 0: the seller must not gain by cancelling, c q - p <= 0, so
    # the high type pays at least 3/4 x <= 1/4: x <= 1/3; surplus 3/4 + (1/2)(1/4)(1/3) = 19/24.
    vals = certified_values(types, prior, 1, Fr(3, 4), Fr(1, 4), 2, F=0)
    print("with pre-draw rescission at penalty 0:", best(vals, 2), "(expected 19/24)")
    ok &= best(vals, 2) == Fr(19, 24)
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    _selftest()
