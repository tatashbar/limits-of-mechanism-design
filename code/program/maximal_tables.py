"""Section 7.2, Lemma 7.2 (service in a maximal table): if H/B <= 2, every maximal table has
x_ij + y_ij >= z/2 in every cell.

Maximal tables are produced as optima of the comparison linear program of Section 7.1 with
random strictly positive weights on the shares (an optimum of such a program is maximal: a
dominating feasible table with one strict increase would raise the weighted sum). 3,000
random instances (one to four intervals per buyer, random cuts, caps, static or with pre-draw
rescission); in three of every four H/B = 1 + w/B <= 2. Floating point (scipy, HiGHS;
tolerance 1e-9). For information only, the smallest margin is also printed for the tables
with H/B > 2, which the lemma does not cover.

Run from the repository root:  python3 -I -B code/program/maximal_tables.py
Needs numpy and scipy. About 20 seconds.
"""
import random
import numpy as np
from scipy.optimize import linprog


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

rnd = random.Random(7)
worst, n = 10.0, 0
worst_out = 10.0
for trial in range(3000):
    s1, s2 = rnd.randint(1, 4), rnd.randint(1, 4)
    a = 1.0
    c = a + rnd.uniform(0.01, 2.0)
    u = rnd.uniform(0.01, 1.0)
    B = c + u
    hyp = trial % 4 != 3
    w = rnd.uniform(0.01, 1.0) * B if hyp else B * rnd.uniform(1.05, 6.0)
    F = None if rnd.random() < 0.6 else rnd.uniform(0, 1.5)
    b = rnd.uniform(0.0, 1.3 * a) if rnd.random() < 0.8 else rnd.uniform(0, B + w)
    z = min(1.0, b / a) if F is None else min(1.0, b / a, (b + F) / c)
    qc = [0] + sorted(rnd.random() for _ in range(s1 - 1)) + [1]
    rc = [0] + sorted(rnd.random() for _ in range(s2 - 1)) + [1]
    wts = np.array([rnd.uniform(0.01, 1.0) for _ in range(2 * s1 * s2)])
    _, x, y = solve_table(qc, rc, b, a, c, u, w, F=F, weights=wts)
    margin = float(np.min(x + y)) - z / 2
    if hyp:
        worst = min(worst, margin); n += 1
    else:
        worst_out = min(worst_out, margin)
print("   %d maximal tables with H/B<=2: smallest value of min cell (x+y) - z/2 = %.3e" % (n, worst))
print("   tables with H/B>2 (information only): smallest margin = %.3e" % worst_out)
check("Lemma 7.2 holds on all random maximal tables with H/B <= 2", worst >= -1e-9)
print("RESULT: PASS" if ok else "RESULT: FAIL")
