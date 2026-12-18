"""Section 2.1: Theorem 2.1 (binary efficiency threshold) on the binary cube {a,1}^{nm}
(no retention value).

Full efficiency holds exactly when k >= 2^ceil(D) and b >= a D, D = m(n-1)/n (with lotteries);
with deterministic allocations the cap threshold is a ceil(D).

Part A  Message threshold, by brute force over all partition profiles: with 2^ceil(D) - 1
        messages no partition profile admits an efficient allocation at every message profile
        (an efficient lottery exists at a message profile only if, on every good, all type
        profiles in it that have a high buyer share a common high buyer); with 2^ceil(D)
        messages one does. Pairs (n, m) = (1,1), (1,2), (2,1), (2,2), (3,1), (3,2), (4,1), and
        (2,3) below the threshold (at the threshold see Part C).
Part B  Cap threshold, by linear programs with full reporting: the least cap of an efficient
        mechanism that is dominant-strategy incentive compatible and individually rational
        against every opposing report, with charges in [0, b], is exactly a D (certified exact
        optimum, primal and dual) for six (n, m) and a = 1/2, 1/3; with deterministic
        allocations and one good it is exactly a ceil(D) for n = 2, 3 (all efficient
        deterministic tables enumerated, the least cap of each certified exactly).
Part C  The construction of the proof (fixed priority orders on n f goods, a uniformly random
        order on the remaining r goods, charges replaced by their deterministic conditional
        means): dominance, participation, efficiency at every type profile, largest mean charge
        a D and ceil(D) reported bits, exactly, for eight (n, m) at a = 1/2; the variant with fixed
        orders everywhere has largest charge at most a ceil(D).
Exact rational arithmetic (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/binary/efficiency_threshold.py
Needs numpy and scipy. About 20 seconds.
"""
import importlib.util
import math
import os
from fractions import Fraction as Fr
from itertools import permutations, product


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


# ---------------------------------------------------------------- Part A
def efficient_partition_exists(n, m, k):
    T = list(product([0, 1], repeat=m))            # 1 = high
    parts = ilp.partitions(len(T), k)

    def cells(pt):
        d = {}
        for ti, lab in enumerate(pt):
            d.setdefault(lab, []).append(ti)
        return [tuple(v) for v in d.values()]
    cell_lists = [cells(pt) for pt in parts]
    memo = {}

    def compatible(cellprofile):
        if cellprofile in memo:
            return memo[cellprofile]
        res = True
        for j in range(m):
            common = set(range(n))
            for th in product(*cellprofile):
                hs = {i for i in range(n) if T[th[i]][j] == 1}
                if hs:
                    common &= hs
            if not common:
                res = False
                break
        memo[cellprofile] = res
        return res
    for prof in product(range(len(parts)), repeat=n):
        if list(prof) != sorted(prof):
            continue                               # the condition is symmetric in the buyers
        if all(compatible(cp) for cp in product(*[cell_lists[x] for x in prof])):
            return True
    return False


# ---------------------------------------------------------------- Part B
def least_cap(n, m, a):
    """Least cap of an efficient full-reporting mechanism with lotteries (exact)."""
    T = [tuple(Fr(a) if bit == 0 else Fr(1) for bit in t) for t in product([0, 1], repeat=m)]
    profs = list(product(range(len(T)), repeat=n))
    lp = clp.LinearProgram()
    X, P = {}, {}
    bvar = lp.var()
    for s in profs:
        for j in range(m):
            vals = [T[s[i]][j] for i in range(n)]
            hi = max(vals)
            eff = [i for i in range(n) if vals[i] == hi]
            for i in range(n):
                X[s, i, j] = lp.var() if i in eff else None
            lp.add_le({X[s, i, j]: 1 for i in eff}, 1)          # the good goes to a highest buyer
            lp.add_le({X[s, i, j]: -1 for i in eff}, -1)        # with probability one (a > 0)
        for i in range(n):
            P[s, i] = lp.var()
            lp.add_le({P[s, i]: 1, bvar: -1}, 0)                # charge <= b

    def util_row(s, i, w, sign):
        row = {}
        for j in range(m):
            if X[s, i, j] is not None:
                row[X[s, i, j]] = row.get(X[s, i, j], 0) + sign * w[j]
        row[P[s, i]] = row.get(P[s, i], 0) - sign
        return row
    for s in profs:
        for i in range(n):
            w = T[s[i]]
            lp.add_le(util_row(s, i, w, -1), 0)                 # participation
            for z in range(len(T)):
                if z == s[i]:
                    continue
                sz = list(s)
                sz[i] = z
                row = util_row(s, i, w, -1)
                for key, v in util_row(tuple(sz), i, w, 1).items():
                    row[key] = row.get(key, 0) + v
                lp.add_le(row, 0)                               # deviation to z
    lp.add_obj(bvar, -1)
    return -lp.certified_max()


def least_cap_deterministic_one_good(n, a):
    T = [Fr(a), Fr(1)]
    profs = list(product(range(2), repeat=n))
    choices = []
    for s in profs:
        vals = [T[s[i]] for i in range(n)]
        hi = max(vals)
        choices.append([i for i in range(n) if vals[i] == hi])
    best = None
    for pick in product(*choices):
        alloc = {s: pick[t] for t, s in enumerate(profs)}
        lp = clp.LinearProgram()
        bvar = lp.var()
        P = {(s, i): lp.var() for s in profs for i in range(n)}
        for s in profs:
            for i in range(n):
                w = T[s[i]]
                xi = 1 if alloc[s] == i else 0
                lp.add_le({P[s, i]: 1, bvar: -1}, 0)
                lp.add_le({P[s, i]: 1}, w * xi)                  # participation
                for z in range(2):
                    if z == s[i]:
                        continue
                    sz = list(s)
                    sz[i] = z
                    sz = tuple(sz)
                    xz = 1 if alloc[sz] == i else 0
                    lp.add_le({P[s, i]: 1, P[sz, i]: -1}, w * (xi - xz))
        lp.add_obj(bvar, -1)
        try:
            v = -lp.certified_max()
        except clp.CertificateError:
            continue                                              # no prices for this table
        if best is None or v < best:
            best = v
    return best


# ---------------------------------------------------------------- Part C
def construction_check(n, m, a, deterministic=False):
    f, r = divmod(m, n)
    orders_fixed = []
    for g in range(n * f):
        last = g % n
        orders_fixed.append([i for i in range(n) if i != last] + [last])
    rand_goods = list(range(n * f, m))
    if deterministic:
        rand_orders = [[list(range(n))] for _ in rand_goods]
    else:
        rand_orders = [list(map(list, permutations(range(n)))) for _ in rand_goods]

    def reports(i):
        gs = [g for g in range(n * f) if orders_fixed[g][-1] != i]
        for t, g in enumerate(rand_goods):
            if any(o[-1] != i for o in rand_orders[t]):
                gs.append(g)
        return gs
    rep = [reports(i) for i in range(n)]
    nbits = max(len(x) for x in rep)
    T = list(product([0, 1], repeat=m))

    def val(bit):
        return Fr(1) if bit else Fr(a)

    def msg(i, t):
        return tuple(t[g] for g in rep[i])
    M = [sorted(set(msg(i, t) for t in T)) for i in range(n)]

    def outcome(s):
        x = [[Fr(0)] * m for _ in range(n)]
        pay = [Fr(0)] * n

        def bit(i, g):
            return s[i][rep[i].index(g)]
        for g in range(m):
            if g < n * f:
                ords, wt = [orders_fixed[g]], Fr(1)
            else:
                ords = rand_orders[g - n * f]
                wt = Fr(1, len(ords))
            for o in ords:
                winner = None
                for i in o[:-1]:
                    if bit(i, g) == 1:
                        winner = i
                        break
                if winner is None:
                    x[o[-1]][g] += wt
                else:
                    x[winner][g] += wt
                    pay[winner] += wt * Fr(a)
        return x, pay
    out = {s: outcome(s) for s in product(*M)}
    cap = max(max(p) for (_, p) in out.values())
    ok = True
    for i in range(n):
        others = [M[l] for l in range(n) if l != i]
        for t in T:
            w = [val(bit) for bit in t]
            own = msg(i, t)
            for u in product(*others):
                def prof(si):
                    lst = list(u)
                    lst.insert(i, si)
                    return tuple(lst)
                x, p = out[prof(own)]
                U = sum(w[g] * x[i][g] for g in range(m)) - p[i]
                ok &= U >= 0
                for z in M[i]:
                    xz, pz = out[prof(z)]
                    ok &= sum(w[g] * xz[i][g] for g in range(m)) - pz[i] <= U
    eff = True
    for th in product(range(len(T)), repeat=n):
        s = tuple(msg(i, T[th[i]]) for i in range(n))
        x, _ = out[s]
        for g in range(m):
            hs = [i for i in range(n) if T[th[i]][g] == 1]
            if hs:
                eff &= sum(x[i][g] for i in hs) == 1
            else:
                eff &= sum(x[i][g] for i in range(n)) == 1
    return ok, eff, cap, nbits, max(len(x) for x in M)


def main():
    print("Part A. Message threshold 2^ceil(D), D = m(n-1)/n")
    for (n, m) in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (2, 3)]:
        D = Fr(m * (n - 1), n)
        kstar = 2 ** math.ceil(D)
        below = efficient_partition_exists(n, m, kstar - 1) if kstar > 1 else False
        if (n, m) == (2, 3):
            check(not below, "n = %d, m = %d: no efficient partition profile with %d messages (%d suffice by Part C)"
                  % (n, m, kstar - 1, kstar))
            continue
        at = efficient_partition_exists(n, m, kstar)
        check(not below and at, "n = %d, m = %d: efficient partition profile with %d messages: no; with %d: yes"
              % (n, m, kstar - 1, kstar))

    print("Part B. Cap threshold a D (lotteries) and a ceil(D) (deterministic, one good)")
    for a in (Fr(1, 2), Fr(1, 3)):
        for (n, m) in [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (2, 3)]:
            D = Fr(m * (n - 1), n)
            v = least_cap(n, m, a)
            check(v == a * D, "a = %s, n = %d, m = %d: least cap of an efficient mechanism = %s = a D (exact)"
                  % (a, n, m, v))
    for n in (2, 3):
        a = Fr(1, 2)
        v = least_cap_deterministic_one_good(n, a)
        D = Fr(n - 1, n)
        check(v == a * math.ceil(D), "deterministic, m = 1, n = %d, a = 1/2: least cap %s = a ceil(D) (exact)" % (n, v))

    print("Part C. The random-priority construction (a = 1/2)")
    for (n, m) in [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 4), (4, 2)]:
        a = Fr(1, 2)
        D = Fr(m * (n - 1), n)
        ok, eff, cap, nbits, nm = construction_check(n, m, a)
        check(ok and eff and cap == a * D and nbits == math.ceil(D),
              "n = %d, m = %d: dominant and individually rational %s, efficient %s, largest mean charge %s "
              "(a D = %s), bits %d (ceil D = %d), messages %d" % (n, m, ok, eff, cap, a * D, nbits, math.ceil(D), nm))
        ok, eff, cap, nbits, nm = construction_check(n, m, a, deterministic=True)
        check(ok and eff and cap <= a * math.ceil(D) and nbits <= math.ceil(D),
              "n = %d, m = %d, fixed orders on every good: largest charge %s <= a ceil(D) = %s"
              % (n, m, cap, a * math.ceil(D)))
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
