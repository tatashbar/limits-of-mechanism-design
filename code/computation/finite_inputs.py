"""Section 10, paragraph "Finite inputs": the number of partition tuples and the size of each
linear program.

  1. The number of partitions of N_i types into at most k nonempty cells is
     sum_{s <= min(k, N_i)} S(N_i, s) (Stirling numbers of the second kind): compared with a
     direct enumeration for N, k <= 6; Bell numbers 15 (four binary types, Section 2) and 5
     (three target types, m = 2).
  2. For one tuple of partitions with message sets S_i and A = prod_i |S_i| message profiles,
     the linear program of Theorem 1.1 as built by code/common/implementation_lp.py has
     n(m+1)A variables and (m+n)A + sum_i N_i A rows for supply, caps, dominance and
     participation (|S_i| - 1 deviations and one participation row per type and opposing
     profile), and nA more rows with rescission: counted on the programs themselves for
     random partitions of random type sets (n = 2, 3; m = 1, 2, 3).
Exact integer arithmetic.

Run from the repository root:  python3 -I -B code/computation/finite_inputs.py
Needs numpy and scipy (only to load the program builder). About 5 seconds.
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


ilp = _load("implementation_lp", "..", "common", "implementation_lp.py")
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def stirling2(n, k):
    if n == k == 0:
        return 1
    if n == 0 or k == 0:
        return 0
    return k * stirling2(n - 1, k) + stirling2(n - 1, k - 1)


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


def main():
    ok = True
    for N in range(1, 7):
        for k in range(1, 7):
            direct = sum(1 for P in set_partitions(list(range(N))) if len(P) <= k)
            formula = sum(stirling2(N, s) for s in range(1, min(k, N) + 1))
            ok &= direct == formula == len(ilp.partitions(N, k))
    check(ok, "partitions into at most k cells = sum of Stirling numbers = the generator used by the programs (N, k <= 6)")
    check(sum(stirling2(4, s) for s in range(1, 5)) == 15 and sum(stirling2(3, s) for s in range(1, 4)) == 5,
          "Bell(4) = 15 partitions of the four binary types, Bell(3) = 5 of the three target types (m = 2)")

    rng = random.Random(10)
    ok = True
    cases = 0
    for _ in range(60):
        n = rng.choice([2, 3])
        m = rng.choice([1, 2, 3])
        types, parts = [], []
        for i in range(n):
            Ni = rng.randint(1, 4)
            types.append([tuple(Fr(rng.randint(0, 4), 2) for _ in range(m)) for _ in range(Ni)])
            k = rng.randint(1, Ni)
            parts.append(rng.choice(ilp.partitions(Ni, k)))
        prior = {th: Fr(1, 1) / len(list(product(*[range(len(t)) for t in types])))
                 for th in product(*[range(len(t)) for t in types])}
        sizes = [len(set(pt)) for pt in parts]
        A = 1
        for s_ in sizes:
            A *= s_
        Ns = [len(t) for t in types]
        lp, _ = ilp.implementation_lp(types, prior, parts, m, Fr(1, 2), Fr(1))
        lpF, _ = ilp.implementation_lp(types, prior, parts, m, Fr(1, 2), Fr(1), F=Fr(1, 3))
        ok &= lp.nvar == n * (m + 1) * A
        ok &= len(lp.rows) == (m + n) * A + sum(Ns) * A
        ok &= len(lpF.rows) == len(lp.rows) + n * A
        cases += 1
    check(ok, "%d random instances: n(m+1)A variables, (m+n)A + sum_i N_i A rows, plus nA rows with rescission" % cases)
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
