"""Section 5.2: Lemma 5.1 (removing low reports), Theorems 5.2 and 5.3 and the example after
Theorem 5.3; also the balancing step used in Theorems 3.1 and 5.2.

Part A  Lemma 5.1, the radial inequality: for 300 random finite menus (x_s, p_s) with a null
        option, (x_sj - z)_+ <= U(a e_j)/a; the chain a E_S q(SY) >= E_S g(S) >= U(Y) - U(0)
        >= U(a e_J), U(0) = 0, exactly on 1,500 random rational points Y of the top faces
        (S has distribution function s^m); and the averaged inequality sum_j U(a e_j) <= m a Q
        by Monte Carlo (floating point, 40,000 draws per menu, within four standard errors).
Part B  f_t(l+1) - f_t(l) = p E min{t, (1 - t X_l)_+}, positive for t > 0 and weakly decreasing;
        the maximum of sum_j f_t(l_j) over all load vectors with l_j <= n and sum l_j <= n K is
        B_n(K, t) (m <= 4, n <= 5); the cyclic consecutive blocks repeat no item and balance
        every prefix (m <= 6, n <= 8).
Part C  Theorem 5.2: on 200 random discrete instances with ordered premia, greedy filling in
        buyer order has value sum_u (delta_u - delta_{u+1}) (service of the first u buyers), and
        every prefix is bounded by B_u(K, z).
Part D  Theorem 5.3: the added service covers the replacement errors when eps <= delta(1-p)^(n-1)
        (2,000 random exact cases); the first-best formula m int_0^Dmax [1 - (1 - p P(D > y))^n] dy
        against a direct expectation (n = 3, m = 2, uniform premium on [1/4, 3/4], p = 1/8,
        symbolic); the example after the proof meets every hypothesis for m, n <= 11.
Exact rational or symbolic arithmetic except the Monte Carlo average of Part A.
Theorems 5.2 and 5.3 concern continuous types: their proofs are in the text; this program
tests the finite steps of the proofs.

Run from the repository root:  python3 -I -B code/continuous/low_cube_and_ordered.py
Needs numpy and sympy. About 30 seconds.
"""
from fractions import Fraction as Fr
from itertools import product
import math
import random
import numpy as np
import sympy as sp

FAIL = []
rng = random.Random(5)


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  FAIL:", msg)
    return cond


# ---------------------------------------------------------------- Part A
def part_A():
    print("Part A. Lemma 5.1 (radial inequality)")
    exact_ok, n_exact = True, 0
    mc_ok = True
    clip_ok = True
    for trial in range(300):
        m = rng.randint(1, 3)
        a = Fr(1)
        b = Fr(rng.randint(0, 8), 4)
        z = min(Fr(1), b / a)
        S = rng.randint(1, 5)
        menu = [([Fr(0)] * m, Fr(0))]
        for _ in range(S):
            x = [Fr(rng.randint(0, 4), 4) for _ in range(m)]
            menu.append((x, Fr(rng.randint(0, int(4 * b)), 4) if b > 0 else Fr(0)))
        U = lambda w: max(sum(wi * xi for wi, xi in zip(w, x)) - p for x, p in menu)
        # (x_sj - z)_+ <= U(a e_j)/a for every menu item (IR on the cube + cap)
        for x, p in menu:
            for j in range(m):
                e = [a if l == j else Fr(0) for l in range(m)]
                clip_ok &= max(Fr(0), x[j] - z) <= U(e) / a
        # exact chain on random Y
        for _ in range(5):
            J = rng.randrange(m)
            Y = [a if l == J else Fr(rng.randint(0, 12), 12) * a for l in range(m)]
            lines = [(sum(yi * xi for yi, xi in zip(Y, x)), p, sum(x)) for x, p in menu]
            # upper envelope of s*slope - p on [0,1]: breakpoints
            cand = {Fr(0), Fr(1)}
            for (s1, p1, _) in lines:
                for (s2, p2, _) in lines:
                    if s1 != s2:
                        t = (p1 - p2) / (s1 - s2)
                        if 0 < t < 1:
                            cand.add(t)
            cand = sorted(cand)
            Eg = Fr(0); Eq = Fr(0); Ig = Fr(0)
            for lo, hi in zip(cand, cand[1:]):
                mid = (lo + hi) / 2
                best = max(lines, key=lambda L: (mid * L[0] - L[1], L[0]))
                g, q = best[0], best[2]
                Eg += g * (hi ** m - lo ** m)
                Eq += q * (hi ** m - lo ** m)
                Ig += g * (hi - lo)
            UY, U0 = U(Y), U([Fr(0)] * m)
            ej = [a if l == J else Fr(0) for l in range(m)]
            exact_ok &= a * Eq >= Eg >= Ig and Ig == UY - U0 and UY - U0 >= U(ej) and U0 == 0
            n_exact += 1
        # Monte Carlo average over the uniform cube
        N = 40000
        X = np.random.default_rng(trial).random((N, m)) * float(a)
        xs = np.array([[float(v) for v in x] for x, p in menu])
        ps = np.array([float(p) for x, p in menu])
        vals = X @ xs.T - ps
        ch = np.argmax(vals, axis=1)
        q = xs.sum(axis=1)[ch]
        Q, se = q.mean(), q.std() / math.sqrt(N)
        lhs = sum(float(U([a if l == j else Fr(0) for l in range(m)])) for j in range(m))
        mc_ok &= lhs <= m * float(a) * (Q + 4 * se) + 1e-12
    print(f"  (x_sj - z)_+ <= U(a e_j)/a on all menus: {clip_ok}")
    print(f"  exact chain a E q(SY) >= E g(S) >= U(Y) - U(0) >= U(a e_J), U(0)=0, on {n_exact} rational Y: {exact_ok}")
    print(f"  Monte Carlo: sum_j U(a e_j) <= m a Q (within 4 s.e.) on 300 random menus: {mc_ok}")
    check(clip_ok and exact_ok and mc_ok, "Lemma 5.1 radial inequality")


# ---------------------------------------------------------------- Part B
def binom_pmf(l, p, x):
    return math.comb(l, x) * p ** x * (1 - p) ** (l - x)


def f_iid(z, l, p):
    return sum(binom_pmf(l, p, x) * min(Fr(1), z * x) for x in range(l + 1))


def Bcal(u, K, z, m, f):
    l, e = divmod(u * K, m)
    val = (m - e) * f(z, l)
    if e:
        val += e * f(z, l + 1)
    return val


def part_B():
    print("Part B. f_t increments, concavity, balancing, cyclic blocks")
    ok_inc = True
    for p in [Fr(1, 7), Fr(1, 4), Fr(1, 2), Fr(9, 10)]:
        for t in [Fr(0), Fr(1, 5), Fr(1, 3), Fr(1, 2), Fr(3, 4), Fr(1)]:
            prev = None
            for l in range(0, 12):
                inc = f_iid(t, l + 1, p) - f_iid(t, l, p)
                rhs = p * sum(binom_pmf(l, p, x) * min(t, max(Fr(0), 1 - t * x)) for x in range(l + 1))
                ok_inc &= inc == rhs and inc >= 0 and (t == 0 or inc > 0)
                if prev is not None:
                    ok_inc &= inc <= prev
                prev = inc
    print(f"  f_t(l+1) - f_t(l) = p E min(t, (1 - t X_l)_+), positive for t > 0, weakly decreasing: {ok_inc}")
    check(ok_inc, "increments")
    ok_bal = True
    for m in range(1, 5):
        for n in range(1, 6):
            for K in range(0, m + 1):
                for p in [Fr(1, 5), Fr(1, 2)]:
                    for t in [Fr(1, 3), Fr(1)]:
                        best = max(sum(f_iid(t, l, p) for l in L)
                                   for L in product(range(n + 1), repeat=m) if sum(L) <= n * K)
                        ok_bal &= best == Bcal(n, K, t, m, lambda z, l: f_iid(z, l, p))
    print(f"  max over load vectors (l_j <= n, sum <= nK) equals B_n(K,t) for m<=4, n<=5: {ok_bal}")
    check(ok_bal, "balancing")
    ok_cyc = True
    for m in range(1, 7):
        for K in range(1, m + 1):
            for n in range(1, 9):
                lists = [[(i * K + r) % m for r in range(K)] for i in range(n)]
                ok_cyc &= all(len(set(L)) == K for L in lists)
                for u in range(1, n + 1):
                    loads = [0] * m
                    for i in range(u):
                        for j in lists[i]:
                            loads[j] += 1
                    ok_cyc &= max(loads) - min(loads) <= 1 and sum(loads) == u * K
    print(f"  cyclic consecutive blocks: no repeated item, every prefix balanced (m<=6, n<=8): {ok_cyc}")
    check(ok_cyc, "cyclic blocks")


# ---------------------------------------------------------------- Part C
def part_C():
    print("Part C. Theorem 5.2: greedy fill in buyer order and summation by parts")
    ok = True
    for trial in range(200):
        n = rng.randint(1, 4); m = rng.randint(1, 3)
        K = rng.randint(1, m)
        p = Fr(rng.randint(1, 9), 10 * m)
        z = Fr(rng.randint(1, 6), 6)
        delta = sorted([Fr(rng.randint(1, 20), 4) for _ in range(n)], reverse=True) + [Fr(0)]
        lists = [rng.sample(range(m), K) for _ in range(n)]
        lhs = Fr(0)
        prefix = [Fr(0)] * (n + 1)
        for th in product(range(m + 1), repeat=n):     # 0 = inactive, j+1 = target j
            w = Fr(1)
            for x in th:
                w *= (1 - m * p) if x == 0 else p
            served = [Fr(0)] * m
            val = Fr(0)
            for i in range(n):
                if th[i] and (th[i] - 1) in lists[i]:
                    j = th[i] - 1
                    y = min(z, 1 - served[j])
                    served[j] += y
                    val += delta[i] * y
                prefix[i + 1] += w * sum(served)
            lhs += w * val
        rhs = sum((delta[u - 1] - delta[u]) * prefix[u] for u in range(1, n + 1))
        ok &= lhs == rhs
        cyc = [[(i * K + r) % m for r in range(K)] for i in range(n)]
        ok &= all(prefix[u] <= Bcal(u, K, z, m, lambda zz, l: f_iid(zz, l, p)) for u in range(1, n + 1))
    print(f"  identity and prefix bounds on 200 random instances: {ok}")
    check(ok, "Theorem 5.2 bookkeeping")


# ---------------------------------------------------------------- Part D
def part_D():
    print("Part D. Theorem 5.3 and the example")
    ok = True
    for _ in range(2000):
        n = rng.randint(1, 8); p = Fr(rng.randint(1, 9), 20)
        delta = Fr(rng.randint(1, 10), 4); z = Fr(rng.randint(1, 4), 4)
        eps = delta * (1 - p) ** (n - 1) * Fr(rng.randint(0, 10), 10)
        K = rng.randint(1, 6); s = rng.randint(0, K)
        rho = [Fr(rng.randint(0, 10), 10) for _ in range(s)]
        nsingle = rng.randint(0, s)
        err = sum(p * z * eps * (1 - r) for r in rho[:nsingle]) + (K - s) * p * z * eps
        gain = delta * z * (1 - p) ** (n - 1) * p * (K - s + sum(1 - r for r in rho))
        ok &= gain >= err
    print(f"  added service covers the replacement errors when eps <= delta (1-p)^(n-1): {ok}")
    check(ok, "Theorem 5.3 bookkeeping")
    # first best for uniform premia: m * int_0^Dmax [1 - (1 - p P(D>y))^n] dy = m E max(0, M)
    y, n_ = sp.symbols('y'), 3
    u, w, pp, m_ = sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(1, 8), 2
    tail = sp.Piecewise((1, y < u), ((u + w - y) / w, y < u + w), (0, True))
    fb_int = m_ * sp.integrate(1 - (1 - pp * tail) ** n_, (y, 0, u + w))
    # direct: number N of target buyers ~ Bin(n, p), max of N iid uniforms on [u, u+w]
    fb_dir = m_ * sum(sp.binomial(n_, k) * pp ** k * (1 - pp) ** (n_ - k) * (u + w * sp.Rational(k, k + 1))
                      for k in range(1, n_ + 1))
    okf = sp.simplify(fb_int - fb_dir) == 0
    print(f"  first-best formula vs direct expectation (n=3, m=2, uniform [1/4,3/4], p=1/8): {okf}")
    check(okf, "first-best formula")
    # example: a=1, c=2, p0=3/4, D uniform on [1/2-eta, 1/2+eta], eta=(1-p)^(n-1)/4
    oke = True
    for m in range(1, 12):
        for n in range(1, 12):
            a, c, p0 = Fr(1), Fr(2), Fr(3, 4)
            p = (1 - p0) / m
            eta = (1 - p) ** (n - 1) / 4
            delta, Dmin, Dmax = Fr(1, 2), Fr(1, 2) - eta, Fr(1, 2) + eta
            r = c - a
            oke &= Dmin > 0 and r >= Dmax and p0 * r >= (m + 1) * p * delta
            oke &= eta <= delta * (1 - p) ** (n - 1) and eta > 0
    print(f"  example meets r >= Dmax, p0 r >= (m+1) p delta, spread bound, D > 0 for m,n <= 11: {oke}")
    check(oke, "example hypotheses")


if __name__ == "__main__":
    part_A()
    part_B()
    part_C()
    part_D()
    print("RESULT: PASS" if not FAIL else f"RESULT: FAIL ({len(FAIL)} failures)")
