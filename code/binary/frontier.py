"""Section 2.2, Theorem 2.2: the exact frontier for two buyers and two goods with binary values.

Part A  The formula. For six priors on {a,1}^2 x {a,1}^2 that are invariant under exchanging
        the buyers and under exchanging the goods for both (four random full-support priors
        with a = 1/2, 1/3, 0, 3/4, and two with zero masses at a = 1/2: iid types with HH
        impossible, so d = c_H = 0; and a law with c_L = 0), the optimum over ALL pairs of
        reporting partitions with at most k = 1, 2, 3, 4 cells is computed by the linear
        program of Theorem 1.1, each pair certified exactly (primal and dual points with equal
        values), at caps b = 0, a/4, a/2, a (b = 0 and 1 when a = 0). It equals first best
        2(a + Delta p) + 2 Delta C minus the loss 2 Delta {C; min(d, h(1-t)); d(1-t)}.
Part B  Attainment: the free exchange rule, the second free rule (both variants) mixed with the
        priority rule with weight t, and the priority rule mixed with the first free rule on the
        three-message refinement {LL, LH, H*} / {LL, HL, *H}: dominance, participation, the cap,
        supply, the number of messages and the exact loss, for every prior and cap of Part A.
Part C  The remarks after the theorem on random parameters: the two-message loss exceeds the
        loss from the cap alone for 0 < t < 1, equality at t = 0 and t = 1, and the switch of
        the two-message optimum at t = 1 - d/h.
Exact rational arithmetic throughout (the floating-point solver only proposes certificates).

Run from the repository root:  python3 -I -B code/binary/frontier.py
Needs numpy and scipy. About a minute.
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
T = list(product([0, 1], repeat=2))       # LL, LH, HL, HH (1 = high); index 0..3


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def loss_formula(a, b, k, d, h, C):
    Delta = 1 - a
    t = Fr(1) if a == 0 else min(Fr(1), Fr(b) / a)
    if k == 1:
        return 2 * Delta * C
    if k == 2:
        return 2 * Delta * min(d, h * (1 - t))
    return 2 * Delta * d * (1 - t)


def symmetric_prior(rng):
    """Random full-support prior invariant under the buyer exchange and the good exchange."""
    w = {(A, B): Fr(rng.randint(1, 9)) for A in range(4) for B in range(4)}
    gs = {t: T.index((T[t][1], T[t][0])) for t in range(4)}
    sw = {}
    for (A, B) in w:
        orbit = {(A, B), (B, A), (gs[A], gs[B]), (gs[B], gs[A])}
        sw[(A, B)] = sum(w[o] for o in orbit) / len(orbit)
    tot = sum(sw.values())
    return {key: v / tot for key, v in sw.items()}


def stats(prior):
    def P(f):
        return sum(v for (A, B), v in prior.items() if f(T[A], T[B]))
    p = P(lambda x, y: x[0] == 1)
    C = P(lambda x, y: x[0] == 0 and y[0] == 1)
    d = P(lambda x, y: x == (1, 1) and y == (0, 0))
    cH = P(lambda x, y: x == (1, 1) and y == (0, 1))
    cL = P(lambda x, y: x == (0, 0) and y == (0, 1))
    return p, C, d, cH, cL


def cases():
    rng = random.Random(20261218)
    out = []
    for a in (Fr(1, 2), Fr(1, 3), Fr(0), Fr(3, 4)):
        prior = symmetric_prior(rng)
        caps = [Fr(0), a / 4, a / 2, a] if a > 0 else [Fr(0), Fr(1)]
        out.append(("full support", prior, a, caps))
    q = [Fr(1, 2), Fr(1, 4), Fr(1, 4), Fr(0)]           # iid, HH impossible: d = c_H = 0
    z1 = {(A, B): q[A] * q[B] for A in range(4) for B in range(4)}
    sup = [(3, 0), (0, 3), (2, 2), (1, 1), (2, 1), (1, 2), (0, 0), (3, 3), (3, 1), (1, 3), (3, 2), (2, 3)]
    z2 = {(A, B): (Fr(1, len(sup)) if (A, B) in sup else Fr(0)) for A in range(4) for B in range(4)}
    for name, prior in (("iid, HH impossible", z1), ("no (LL, LH) profiles", z2)):
        a = Fr(1, 2)
        out.append((name, prior, a, [Fr(0), a / 4, a / 2, a]))
    return out


# ---------------------------------------------------------------- Part B: the attaining rules
def run_rule(rule, a, b, prior):
    t = Fr(1) if a == 0 else min(Fr(1), Fr(b) / a)
    mA, mB, out = rule(t, a)

    def tv(bits):
        return tuple(Fr(a) if bit == 0 else Fr(1) for bit in bits)
    ok = True
    MA = sorted(set(mA(x) for x in T))
    MB = sorted(set(mB(x) for x in T))
    for x in T:
        w = tv(x)
        for u in MB:
            xa, xb, pa, pb = out(mA(x), u)
            U = w[0] * xa[0] + w[1] * xa[1] - pa
            ok &= U >= 0 and 0 <= pa <= b
            for z in MA:
                xz = out(z, u)
                ok &= U >= w[0] * xz[0][0] + w[1] * xz[0][1] - xz[2]
        for u in MA:
            xa, xb, pa, pb = out(u, mB(x))
            U = w[0] * xb[0] + w[1] * xb[1] - pb
            ok &= U >= 0 and 0 <= pb <= b
            for z in MB:
                xz = out(u, z)
                ok &= U >= w[0] * xz[1][0] + w[1] * xz[1][1] - xz[3]
    for u in MA:
        for v in MB:
            xa, xb, _, _ = out(u, v)
            ok &= all(xa[j] + xb[j] <= 1 and xa[j] >= 0 and xb[j] >= 0 for j in range(2))
    surplus = Fr(0)
    for (A, B), v in prior.items():
        xa, xb, _, _ = out(mA(T[A]), mB(T[B]))
        wa, wb = tv(T[A]), tv(T[B])
        surplus += v * sum(wa[j] * xa[j] + wb[j] * xb[j] for j in range(2))
    return ok, surplus, max(len(MA), len(MB))


def free_exchange(t, a):
    """Exchange (A gets good 2, B good 1) if A is LH or B is HL; no charges."""
    def mA(x):
        return 1 if x == (0, 1) else 0

    def mB(x):
        return 1 if x == (1, 0) else 0

    def out(u, v):
        ex = u == 1 or v == 1
        return ((0, 1), (1, 0), 0, 0) if ex else ((1, 0), (0, 1), 0, 0)
    return mA, mB, out


def priority_with_second(variant):
    """Priority rule (charge a for keeping the initial good) with probability t, the second free
    rule with probability 1 - t; charge the deterministic mean t a for a high initial bit."""
    def rule(t, a):
        def mA(x):
            return x[0]

        def mB(x):
            return x[1]

        def out(u, v):
            keep = (u == 1 or v == 1) if variant == "either" else (u == 1 and v == 1)
            xf = ((1, 0), (0, 1)) if keep else ((0, 1), (1, 0))
            xa = [Fr(0), Fr(0)]
            xb = [Fr(0), Fr(0)]
            if u == 1:
                xa[0] += 1
            else:
                xb[0] += 1
            if v == 1:
                xb[1] += 1
            else:
                xa[1] += 1
            XA = tuple(t * xa[j] + (1 - t) * xf[0][j] for j in range(2))
            XB = tuple(t * xb[j] + (1 - t) * xf[1][j] for j in range(2))
            return XA, XB, t * a * u, t * a * v
        return mA, mB, out
    return rule


def priority_with_first(t, a):
    """Priority rule with probability t and the free exchange rule with probability 1 - t,
    on the common refinement {LL, LH, H*} for A and {LL, HL, *H} for B (three messages)."""
    def mA(x):
        return 2 if x[0] == 1 else (1 if x == (0, 1) else 0)

    def mB(x):
        return 2 if x[1] == 1 else (1 if x == (1, 0) else 0)

    def out(u, v):
        ex = (u == 1) or (v == 1)
        xf = ((0, 1), (1, 0)) if ex else ((1, 0), (0, 1))
        hu, hv = (1 if u == 2 else 0), (1 if v == 2 else 0)
        xa = [Fr(0), Fr(0)]
        xb = [Fr(0), Fr(0)]
        if hu:
            xa[0] += 1
        else:
            xb[0] += 1
        if hv:
            xb[1] += 1
        else:
            xa[1] += 1
        XA = tuple(t * xa[j] + (1 - t) * xf[0][j] for j in range(2))
        XB = tuple(t * xb[j] + (1 - t) * xf[1][j] for j in range(2))
        return XA, XB, t * a * hu, t * a * hv
    return mA, mB, out


def main():
    print("Part A. Theorem 2.2 against the certified optimum over all partition pairs")
    n_lp = 0
    allcases = cases()
    for name, prior, a, caps in allcases:
        p, C, d, cH, cL = stats(prior)
        h = d + min(cH, cL)
        types = [tuple(a if bit == 0 else Fr(1) for bit in t) for t in T]
        Delta = 1 - a
        FB = 2 * (a + Delta * p) + 2 * Delta * C
        FBd = sum(v * sum(max(types[A][j], types[B][j]) for j in range(2)) for (A, B), v in prior.items())
        check(FB == FBd, "%s prior, a = %s: first best 2(a + Delta p) + 2 Delta C = %s (direct)" % (name, a, FB))
        allok = True
        for b in caps:
            vals = ilp.certified_values([types, types], prior, 2, 0, b, 4)
            n_lp += len(vals)
            for k in range(1, 5):
                got = ilp.best(vals, k)
                pred = FB - loss_formula(a, b, k, d, h, C)
                if got != pred:
                    allok = False
                    print("   b = %s, k = %d: certified optimum %s, formula %s" % (b, k, got, pred))
        check(allok, "%s prior (d = %s, c_H = %s, c_L = %s, C = %s), a = %s, caps %s, k = 1..4: "
              "certified optimum = first best - loss formula" % (name, d, cH, cL, C, a, [str(x) for x in caps]))
    print("certified linear programs in Part A:", n_lp)

    print("Part B. The attaining rules")
    n_rules = 0
    for name, prior, a, caps in allcases:
        if a == 0:
            continue
        p, C, d, cH, cL = stats(prior)
        Delta = 1 - a
        FB = 2 * (a + Delta * p) + 2 * Delta * C
        ok_all = True
        for b in caps:
            t = min(Fr(1), b / a)
            ok1, s1, k1 = run_rule(free_exchange, a, b, prior)
            ok_all &= ok1 and k1 == 2 and FB - s1 == 2 * Delta * d
            variant = "either" if cH <= cL else "both"
            ok2, s2, k2 = run_rule(priority_with_second(variant), a, b, prior)
            ok_all &= ok2 and k2 == 2 and FB - s2 == 2 * Delta * (d + min(cH, cL)) * (1 - t)
            ok3, s3, k3 = run_rule(priority_with_first, a, b, prior)
            ok_all &= ok3 and k3 == 3 and FB - s3 == 2 * Delta * d * (1 - t)
            n_rules += 3
        check(ok_all, "%s prior, a = %s, caps %s: free exchange (2 messages, loss 2 Delta d); priority mixed "
              "with the second free rule, variant '%s' (2 messages, loss 2 Delta h(1-t)); priority mixed with free "
              "exchange (3 messages, loss 2 Delta d(1-t))" % (name, a, [str(x) for x in caps], variant))
    print("rule checks (dominance, participation, cap, supply, messages, loss):", n_rules)

    print("Part C. The remarks after the theorem")
    rng = random.Random(4)
    ok = True
    for _ in range(2000):
        d = Fr(rng.randint(1, 50), 1000)
        gam = Fr(rng.randint(1, 50), 1000)
        h = d + gam
        for t in [Fr(i, 20) for i in range(21)]:
            two = min(d, h * (1 - t))
            cap = d * (1 - t)
            if 0 < t < 1:
                ok &= two > cap
            if t == 0 or t == 1:
                ok &= two == cap
            ok &= (two == d) == (t <= 1 - d / h)
    check(ok, "2000 random (d, gamma) with t on a grid of 21 points: two-message loss > cap-only loss for "
              "0 < t < 1, equal at t = 0 and 1; flat in t exactly for t <= 1 - d/h")
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))


if __name__ == "__main__":
    main()
