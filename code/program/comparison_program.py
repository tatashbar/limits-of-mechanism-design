"""Section 7: the scalar comparison program (10) at fixed cuts, in floating point, and its links
to Sections 5.3, 6.3 and Theorems 7.3, 7.4.

The linear program of Section 7.1 for fixed cut vectors (shares x, y in [0, 1], x + y <= 1,
monotone in the own index, the cap rows (10) for every opposing interval; P(x) = a x, or
max(a x, c x - F) with pre-draw rescission) is solved by scipy (HiGHS), floating point.
Instance: a = 1, c = 2, u = 1/4, w = 1/2, p = 1/8 (B = 9/4, delta = 1/2).
  (1) Corollary 6.3: at b = 3/4, C_11 = 1/2 and the best single cut adds (10 - 3 sqrt 11)/4 at the
      cut s_0 = 3/(3 + sqrt 11), so the fourth message adds (10 - 3 sqrt 11)/128 and
      G(3/4, 3) = 23/128; Gamma(b) of the corollary equals 2 p^2 (C_21 - C_11) of the program at
      14 caps in (1/2, 3]; the values of Figure 2 (zero up to b = 1/2, the kink near 2.4875, the
      plateau 1.953125 thousandths from b = 5/2).
  (2) Theorem 5.4 at a large cap: the interleaved rule has value delta + (w/6)(1 - 1/(s-1)^2) and
      no random cuts do better, for (s, t) = (1,1), (2,1), (2,2), (3,2), (3,3), (4,3); the
      unbalanced split (3,1) is worse than H(4).
  (3) Theorem 7.3: C_st(b) = (1 - R) delta + R C_st(a) at 30 cut pairs and 4 caps in [a/2, a];
      S_22 = 4(C_22(1) - 1/2) at the cuts q, r of Theorem 7.4 equals J_*; random search over
      1,500 cut pairs: S_22 <= J_*, S_32, S_42 <= 11/100, S_33 <= 2I, S_31 <= I.
  (4) The rounding bound C - C^N <= (s + t - 2)(u + w)/N on 300 random cut pairs.
All in floating point (tolerance 1e-9); the exact statements are proved in the text, and the
exact values of Section 7.4 are certified in code/program/grid_certificates.py and
code/program/five_messages.py.

Run from the repository root:  python3 -I -B code/program/comparison_program.py
Needs numpy and scipy. About a minute and a half.
"""
from fractions import Fraction as Fr
import itertools, math, random
import numpy as np
from scipy.optimize import linprog, minimize_scalar


def solve_table(qc, rc, b, a, c, u, w, F=None, weights=None):
    s, t = len(qc) - 1, len(rc) - 1
    B = c + u
    nx = s * t
    ix = lambda i, j: i * t + j
    iy = lambda i, j: nx + i * t + j
    nv = 2 * nx
    A, rhs = [], []
    for i in range(s):
        for j in range(t):
            rw = np.zeros(nv); rw[ix(i, j)] = 1; rw[iy(i, j)] = 1; A.append(rw); rhs.append(1)
    for j in range(t):
        for i in range(1, s):
            rw = np.zeros(nv); rw[ix(i - 1, j)] = 1; rw[ix(i, j)] = -1; A.append(rw); rhs.append(0)
    for i in range(s):
        for j in range(1, t):
            rw = np.zeros(nv); rw[iy(i, j - 1)] = 1; rw[iy(i, j)] = -1; A.append(rw); rhs.append(0)
    parts = [(a, 0.0)] if F is None else [(a, 0.0), (c, -F)]
    for (slope, icpt) in parts:
        for j in range(t):
            rw = np.zeros(nv); rw[ix(0, j)] += slope
            for i in range(1, s):
                th = B + w * qc[i]
                rw[ix(i, j)] += th; rw[ix(i - 1, j)] -= th
            A.append(rw); rhs.append(b - icpt)
        for i in range(s):
            rw = np.zeros(nv); rw[iy(i, 0)] += slope
            for j in range(1, t):
                th = B + w * rc[j]
                rw[iy(i, j)] += th; rw[iy(i, j - 1)] -= th
            A.append(rw); rhs.append(b - icpt)
    obj = np.zeros(nv)
    for i in range(s):
        for j in range(t):
            pr = (qc[i + 1] - qc[i]) * (rc[j + 1] - rc[j])
            obj[ix(i, j)] = pr * (u + w * (qc[i + 1] + qc[i]) / 2)
            obj[iy(i, j)] = pr * (u + w * (rc[j + 1] + rc[j]) / 2)
    cost = -obj if weights is None else -np.asarray(weights)
    res = linprog(cost, A_ub=np.array(A), b_ub=np.array(rhs), bounds=[(0, 1)] * nv, method='highs')
    assert res.status == 0, res.message
    xv = res.x[:nx].reshape(s, t)
    yv = res.x[nx:].reshape(s, t)
    return float(obj @ res.x), xv, yv


ok = True
def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name)

# ---------------- instance of Section 6.3 / 7 ----------------
a, c, u, w, p = 1.0, 2.0, 0.25, 0.5, 0.125
delta = u + w / 2

# (1) Corollary 6.3: one extra interval (2,1) at b=3/4 adds max_q A(q)R(q) = (10-3sqrt11)/4
b = 0.75
C11 = solve_table([0, 1], [0, 1], b, a, c, u, w)[0]
check("C_11(3/4) = 1/2", abs(C11 - 0.5) < 1e-9)
f = lambda qq: -solve_table([0, qq, 1], [0, 1], b, a, c, u, w)[0]
res = minimize_scalar(f, bounds=(0.01, 0.99), method='bounded', options={'xatol': 1e-10})
gain21 = -res.fun - C11
target = (10 - 3 * math.sqrt(11)) / 4
print("   C_21 - C_11 = %.12f, closed form %.12f, cut %.8f, s0 = %.8f" % (gain21, target, res.x, 3 / (3 + math.sqrt(11))))
check("C_21-C_11 at b=3/4 equals (10-3sqrt11)/4 and the cut is s0", abs(gain21 - target) < 1e-9 and abs(res.x - 3 / (3 + math.sqrt(11))) < 1e-5)
G3 = 2 * (2 * p * (1 - p) * delta * 0.75 + p * p * C11)
check("G(3/4,3) = 23/128", abs(G3 - 23 / 128) < 1e-12)
check("G(3/4,4) - G(3/4,3) = p^2 (C21-C11) summed over the two split goods = (10-3sqrt11)/128",
      abs(2 * p * p * gain21 - (10 - 3 * math.sqrt(11)) / 128) < 1e-10)

# Corollary 6.3 as a function of b (static) against the program, several caps
def Gamma(bb):
    z = min(1.0, bb / a)
    if z <= 0.5:
        return 0.0
    B = c + u; R = 2 * z - 1; C = bb - a * (1 - z)
    s0 = math.sqrt(B) / (math.sqrt(B) + math.sqrt(B + w))
    ss = min(0.5, max(s0, (C / R - B) / w))
    return p * p * w * ss * (1 - ss) * min(R, C / (B + w * ss))
worst = 0
for bb in [0.55, 0.6, 0.75, 0.9, 1.0, 1.5, 2.0, 2.45, 2.48, 2.49, 2.495, 2.5, 2.7, 3.0]:
    c11 = solve_table([0, 1], [0, 1], bb, a, c, u, w)[0]
    g = lambda qq: -solve_table([0, qq, 1], [0, 1], bb, a, c, u, w)[0]
    rr = minimize_scalar(g, bounds=(1e-6, 1 - 1e-6), method='bounded', options={'xatol': 1e-11})
    best = max(-rr.fun, max(-g(k / 400) for k in range(1, 400)))
    worst = max(worst, abs(2 * p * p * (best - c11) - Gamma(bb)))
check("Gamma(b) of Corollary 6.3 = 2p^2(C21-C11) of the program at 14 caps in (1/2, 3] (max err %.1e)" % worst, worst < 1e-9)
# Figure 2: values in thousandths and breakpoints
s0 = 3 / (3 + math.sqrt(11))
bk = (c + u + w * s0)  # b where (C/R-B)/w = s0 at z=1: C=b
print("   Figure 2: Gamma(1)=%.4f, kink at b=%.5f value %.4f, plateau from b=%.3f value %.6f (thousandths)" %
      (1000 * Gamma(1.0), bk, 1000 * Gamma(bk), c + delta, 1000 * Gamma(2.5)))
check("Figure 2: zero up to 1/2, plateau 1000/512=1.953125 from b=c+delta=2.5, kink near 2.4875",
      Gamma(0.5) == 0 and abs(1000 * Gamma(2.6) - 1.953125) < 1e-9 and abs(bk - 2.4875) < 1e-3)

# (2) Theorem 5.4 at a large cap: interleaved rule optimal, value delta + w/6 (1 - 1/(s-1)^2)
bb = c + u + w
def best_C(s1, s2, trials=60, seed=0):
    rnd = random.Random(seed)
    # start from interleaved equal pieces, then random perturbations
    S = s1 + s2
    cuts = [k / (S - 1) for k in range(1, S - 1)]
    q1 = sorted(cuts[0::2] if s1 >= s2 else cuts[1::2])[: s1 - 1]
    q2 = sorted(cuts[1::2] if s1 >= s2 else cuts[0::2])[: s2 - 1]
    base = solve_table([0] + q1 + [1], [0] + q2 + [1], bb, a, c, u, w)[0]
    best = base
    for _ in range(trials):
        a1 = sorted(rnd.random() for _ in range(s1 - 1)); a2 = sorted(rnd.random() for _ in range(s2 - 1))
        best = max(best, solve_table([0] + a1 + [1], [0] + a2 + [1], bb, a, c, u, w)[0])
    return base, best
for (s1, s2) in [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3)]:
    S = s1 + s2
    H = delta + w / 6 * (1 - 1 / (S - 1) ** 2)
    base, best = best_C(s1, s2)
    check("large cap (%d,%d): interleaved value %.10f = delta+w/6(1-1/(s-1)^2) %.10f, random cuts do not beat it" % (s1, s2, base, H),
          abs(base - H) < 1e-9 and best <= H + 1e-9)
base, best = best_C(3, 1)
check("large cap (3,1): value %.6f < H(4) (unbalanced split is worse, as the bound allows)" % best, best < delta + w / 6 * (1 - 1 / 9) - 1e-4)

# (3) Theorem 7.3 scaling at the five-message cuts and at random cuts
v = 0.2955445173940528; qs, rs = 1 - 2 * v + 2 * v * v / 11, 1 - v
maxerr = 0
rnd = random.Random(3)
for trial in range(30):
    if trial == 0:
        qc, rc = [0, qs, 1], [0, rs, 1]
    else:
        qc = [0] + sorted(rnd.random() for _ in range(rnd.randint(0, 2))) + [1]
        rc = [0] + sorted(rnd.random() for _ in range(rnd.randint(0, 2))) + [1]
    Cfull = solve_table(qc, rc, 1.0, a, c, u, w)[0]
    for bb in [0.5, 0.6, 0.75, 0.9]:
        R = 2 * bb / a - 1
        Cb = solve_table(qc, rc, bb, a, c, u, w)[0]
        maxerr = max(maxerr, abs(Cb - ((1 - R) * delta + R * Cfull)))
check("Theorem 7.3: C_st(b) = (1-R)delta + R C_st(a) for fixed cuts, 30 cut pairs x 4 caps (max err %.1e)" % maxerr, maxerr < 1e-9)
C22 = solve_table([0, qs, 1], [0, rs, 1], 1.0, a, c, u, w)[0]
Jstar = 8 * v * (11 - v) * (6 * v * v - 22 * v + 11) / (11 * (11 - 2 * v) ** 2)
check("S_22 = 4(C_22(1)-1/2) at the cuts q,r equals J_* (%.10f vs %.10f)" % (4 * (C22 - 0.5), Jstar), abs(4 * (C22 - 0.5) - Jstar) < 1e-9)
# random search: no 2x2, 3x2 table beats the bounds of Theorem 7.4
I = 4 / (3 + math.sqrt(11)) ** 2
mx = {(2, 2): 0, (3, 2): 0, (3, 3): 0, (3, 1): 0, (4, 2): 0}
for trial in range(1500):
    for (s1, s2) in mx:
        qc = [0] + sorted(rnd.random() for _ in range(s1 - 1)) + [1]
        rc = [0] + sorted(rnd.random() for _ in range(s2 - 1)) + [1]
        mx[(s1, s2)] = max(mx[(s1, s2)], 4 * (solve_table(qc, rc, 1.0, a, c, u, w)[0] - 0.5))
print("   random-search maxima of S:", "{" + ", ".join("%s: %.6f" % (k, val) for k, val in mx.items()) + "}", " I=%.6f J*=%.6f" % (I, Jstar))
check("random search: S_22 <= J_*, S_32,S_42 <= 11/100, S_33 <= 2I, S_31 <= I",
      mx[(2, 2)] <= Jstar + 1e-9 and mx[(3, 2)] <= 0.11 and mx[(4, 2)] <= 0.11 and mx[(3, 3)] <= 2 * I + 1e-9 and mx[(3, 1)] <= I + 1e-9)

# (4) the error bound C - C^N <= (s+t-2)(u+w)/N on random cuts (each cut moved down to the grid)
mxr = -1
for trial in range(300):
    s1, s2 = rnd.randint(1, 4), rnd.randint(1, 4)
    q1 = sorted(rnd.random() for _ in range(s1 - 1)); q2 = sorted(rnd.random() for _ in range(s2 - 1))
    Nn = rnd.choice([3, 5, 8, 13])
    bb = rnd.choice([0.55, 0.75, 1.0, 2.0, 3.0])
    vc = solve_table([0] + q1 + [1], [0] + q2 + [1], bb, a, c, u, w)[0]
    vg = solve_table([0] + [math.floor(x * Nn) / Nn for x in q1] + [1], [0] + [math.floor(x * Nn) / Nn for x in q2] + [1], bb, a, c, u, w)[0]
    mxr = max(mxr, (vc - vg) / ((s1 + s2 - 2) * (u + w) / Nn) if s1 + s2 > 2 else 0)
check("rounding cuts down loses at most (s+t-2)(u+w)/N (300 random cases, worst ratio %.3f)" % mxr, mxr <= 1 + 1e-9)

print("RESULT: PASS" if ok else "RESULT: FAIL")
