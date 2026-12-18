"""Section 1, paragraph "Eliminating prices": the difference-constraint test for prices.

For one buyer and a fixed opposing message profile: messages s with allocation vectors
x_s >= 0, cells of types (additive value vectors) that send each message, and a cap b.
Prices p_s must satisfy the deviation inequalities within cells, participation and
0 <= p_s <= b. The text: prices exist if and only if the graph with arcs z -> s of length
min over the cell of s of w.(x_s - x_z), s -> o of length 0 and o -> s of length
min(b, min over the cell of s of w.x_s) has no negative directed cycle; shortest distances
from the root o then give prices. On 4,000 random instances (one to three goods, one to four
messages, rational data) both directions are checked exactly: either the shortest distances
(Bellman-Ford in fractions) satisfy every constraint, or the negative cycle found sums the
constraints to a contradiction. A floating-point linear feasibility test (scipy) agrees with
the outcome every time (a cross-check only).

Run from the repository root:  python3 -I -B code/model/eliminating_prices.py
Needs numpy and scipy. About 40 seconds.
"""
from fractions import Fraction as Fr
import random
import numpy as np
from scipy.optimize import linprog

rng = random.Random(11)
FAIL = []


def instance():
    m = rng.randint(1, 3)
    S = rng.randint(1, 4)
    x = [[Fr(rng.randint(0, 4), 4) for _ in range(m)] for _ in range(S)]
    cells = [[[Fr(rng.randint(0, 6), 3) for _ in range(m)] for _ in range(rng.randint(1, 3))]
             for _ in range(S)]
    b = Fr(rng.randint(0, 8), 4)
    return m, S, x, cells, b


def dot(w, x):
    return sum(a * c for a, c in zip(w, x))


def graph(m, S, x, cells, b):
    # nodes 0..S-1 messages, S = root o. arc (u, v, length) means p_v - p_u <= length
    arcs = []
    for s in range(S):
        for z in range(S):
            if z != s:
                arcs.append((z, s, min(dot(w, [xs - xz for xs, xz in zip(x[s], x[z])]) for w in cells[s])))
        arcs.append((s, S, Fr(0)))
        arcs.append((S, s, min(b, min(dot(w, x[s]) for w in cells[s]))))
    return arcs


def bellman_ford(nn, arcs, src):
    dist = [None] * nn
    pred = [None] * nn
    dist[src] = Fr(0)
    last = None
    for _ in range(nn):
        last = None
        for (u, v, L) in arcs:
            if dist[u] is not None and (dist[v] is None or dist[u] + L < dist[v]):
                dist[v] = dist[u] + L
                pred[v] = (u, L)
                last = v
    if last is None:
        return dist, None
    # recover a cycle
    v = last
    for _ in range(nn):
        v = pred[v][0]
    cyc, u = [], v
    while True:
        pu, L = pred[u]
        cyc.append((pu, u, L))
        u = pu
        if u == v:
            break
    return dist, cyc


def lp_feasible(m, S, x, cells, b):
    A, ub = [], []
    for s in range(S):
        for w in cells[s]:
            r = np.zeros(S); r[s] = 1; A.append(r); ub.append(float(dot(w, x[s])))
            for z in range(S):
                if z != s:
                    r = np.zeros(S); r[s] = 1; r[z] = -1
                    A.append(r); ub.append(float(dot(w, [a - c for a, c in zip(x[s], x[z])])))
    res = linprog(np.zeros(S), A_ub=np.array(A), b_ub=np.array(ub), bounds=[(0, float(b))] * S,
                  method='highs')
    return res.status == 0


n_feas = n_inf = 0
for trial in range(4000):
    m, S, x, cells, b = instance()
    arcs = graph(m, S, x, cells, b)
    dist, cyc = bellman_ford(S + 1, arcs, S)
    lpf = lp_feasible(m, S, x, cells, b)
    if cyc is None:
        p = [dist[s] - dist[S] for s in range(S)]
        ok = all(0 <= p[s] <= b for s in range(S))
        for s in range(S):
            for w in cells[s]:
                U = dot(w, x[s]) - p[s]
                ok &= U >= 0
                for z in range(S):
                    ok &= U >= dot(w, x[z]) - p[z]
        if not (ok and lpf):
            FAIL.append(trial)
        n_feas += 1
    else:
        ok = sum(L for (_, _, L) in cyc) < 0
        if not (ok and not lpf):
            FAIL.append(trial)
        n_inf += 1
print(f"random instances: {n_feas} feasible (shortest-path prices verified exactly),"
      f" {n_inf} infeasible (negative cycle verified exactly); LP agrees in every case")
print("RESULT: PASS" if not FAIL else f"RESULT: FAIL {FAIL[:10]}")
