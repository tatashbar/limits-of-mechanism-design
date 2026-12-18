"""Linear programs with exact rational certificates (used by several programs of this folder).

A program  max c.x  subject to  A x <= u,  x >= 0  with rational data is solved in floating
point by HiGHS (through scipy). The floating solver only PROPOSES a primal point x and dual
multipliers y. Both are turned into fractions, and the optimum is accepted only if, in exact
integer arithmetic,
    A x <= u,  x >= 0          (x is feasible: c.x is a lower bound on the optimum),
    A^T y >= c,  y >= 0        (y is dual feasible: u.y is an upper bound on the optimum),
    c.x = u.y                  (so both equal the optimum).
If no rational pair passes these tests the function raises CertificateError; no tolerance is
used in any accepted value. Upper bounds on variables are ordinary rows.

Other programs load this file with importlib from code/common/certified_lp.py. Run alone it
tests itself on small programs with known optima.

Run from the repository root:  python3 -I -B code/common/certified_lp.py
Needs numpy and scipy.
"""
from fractions import Fraction as Fr
from math import gcd

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


class CertificateError(Exception):
    pass


def _lcm(a, b):
    return a * b // gcd(a, b)


class LinearProgram:
    """max sum obj[i] x_i  s.t.  rows,  x >= 0. Coefficients may be int or Fraction."""

    def __init__(self):
        self.nvar = 0
        self.rows = []      # (indices, integer coefficients, integer rhs) after scaling
        self.obj = {}

    def var(self):
        self.nvar += 1
        return self.nvar - 1

    def add_le(self, coeffs, rhs):
        """Row sum coeffs[i] x_i <= rhs. coeffs: dict index -> number (zeros dropped)."""
        items = [(i, Fr(v)) for i, v in coeffs.items() if v != 0]
        rhs = Fr(rhs)
        den = rhs.denominator
        for _, v in items:
            den = _lcm(den, v.denominator)
        idx = [i for i, _ in items]
        cof = [int(v * den) for _, v in items]
        self.rows.append((idx, cof, int(rhs * den)))

    def add_obj(self, i, coef):
        self.obj[i] = self.obj.get(i, Fr(0)) + Fr(coef)

    # ------------------------------------------------------------------ solving
    def _arrays(self):
        data, ri, ci = [], [], []
        for r, (idx, cof, _) in enumerate(self.rows):
            for i, v in zip(idx, cof):
                ri.append(r)
                ci.append(i)
                data.append(float(v))
        A = csr_matrix((data, (ri, ci)), shape=(len(self.rows), self.nvar))
        u = np.array([float(rhs) for (_, _, rhs) in self.rows])
        cden = 1
        for v in self.obj.values():
            cden = _lcm(cden, v.denominator)
        cint = [0] * self.nvar
        for i, v in self.obj.items():
            cint[i] = int(v * cden)
        return A, u, cint, cden

    def certified_max(self, return_certificate=False):
        """Exact optimum (Fraction). Raises CertificateError if it cannot be certified."""
        A, u, cint, cden = self._arrays()
        res = linprog(-np.array(cint, dtype=float), A_ub=A, b_ub=u, bounds=(0, None), method="highs")
        if res.status != 0:
            raise CertificateError("solver status %d: %s" % (res.status, res.message))
        xs = res.x
        ys = -res.ineqlin.marginals
        candidates = []
        for D in (10 ** 6, 10 ** 9, 10 ** 12, 10 ** 4):
            candidates.append(([Fr(v).limit_denominator(D) if v > 1e-13 else Fr(0) for v in xs],
                               [Fr(v).limit_denominator(D) if v > 1e-13 else Fr(0) for v in ys]))
        for cand in candidates[:1] + [None] + candidates[1:]:
            if cand is not None:
                x, y = cand
            else:
                # Second way: recover the vertex exactly from the supports of the floating-point
                # solution (tight rows, positive variables, positive multipliers) by exact
                # Gaussian elimination; free coordinates take rounded floating values.
                x, y = self._from_supports(xs, ys, cint)
                if x is None:
                    continue
            val = self._check(x, y, cint)
            if val is not None:
                value = val / cden
                if return_certificate:
                    return value, x, y
                return value
        raise CertificateError("no rational certificate found (float optimum %.12g)" % (-res.fun / cden))

    def _from_supports(self, xs, ys, cint):
        tol = 1e-9
        S = [i for i in range(self.nvar) if xs[i] > tol]
        pos = {i: k for k, i in enumerate(S)}
        tight = []
        for r, (idx, cof, rhs) in enumerate(self.rows):
            lhs = sum(c * xs[i] for i, c in zip(idx, cof))
            if rhs - lhs <= tol * max(1.0, abs(rhs)):
                tight.append(r)
        # primal: A[tight, S] x_S = u[tight]
        eqs = []
        for r in tight:
            idx, cof, rhs = self.rows[r]
            row = {pos[i]: Fr(c) for i, c in zip(idx, cof) if i in pos}
            eqs.append((row, Fr(rhs)))
        xS = _solve(eqs, len(S), [xs[i] for i in S])
        if xS is None:
            return None, None
        x = [Fr(0)] * self.nvar
        for k, i in enumerate(S):
            x[i] = xS[k]
        # dual: multipliers on the tight rows with positive floating value; columns in S tight
        T = [r for r in tight if ys[r] > tol]
        tpos = {r: k for k, r in enumerate(T)}
        cols = {i: {} for i in S}
        for r in T:
            idx, cof, _ = self.rows[r]
            for i, c in zip(idx, cof):
                if i in cols:
                    cols[i][tpos[r]] = Fr(c)
        deqs = [(cols[i], Fr(cint[i])) for i in S]
        yT = _solve(deqs, len(T), [ys[r] for r in T])
        if yT is None:
            return None, None
        y = [Fr(0)] * len(self.rows)
        for k, r in enumerate(T):
            y[r] = yT[k]
        return x, y

    def _check(self, x, y, cint):
        """Exact test of primal feasibility, dual feasibility and equal objectives
        (for the integer objective cint). Returns c.x or None."""
        if any(v < 0 for v in x) or any(v < 0 for v in y):
            return None
        dx = 1
        for v in x:
            dx = _lcm(dx, v.denominator)
        X = [int(v * dx) for v in x]
        for idx, cof, rhs in self.rows:
            if sum(c * X[i] for i, c in zip(idx, cof)) > rhs * dx:
                return None
        dy = 1
        for v in y:
            dy = _lcm(dy, v.denominator)
        Y = [int(v * dy) for v in y]
        col = [0] * self.nvar
        for (idx, cof, _), yr in zip(self.rows, Y):
            if yr:
                for i, c in zip(idx, cof):
                    col[i] += c * yr
        if any(col[i] < cint[i] * dy for i in range(self.nvar)):
            return None
        primal = sum(c * xv for c, xv in zip(cint, X))          # = c.x * dx
        dual = sum(rhs * yr for (_, _, rhs), yr in zip(self.rows, Y))   # = u.y * dy
        if primal * dy != dual * dx:
            return None
        return Fr(primal, dx)


def _solve(eqs, ncols, guess):
    """Exact solution of the linear equations eqs = [(dict col -> Fraction, rhs), ...] in ncols
    unknowns by Gauss-Jordan elimination over the rationals. Columns without a pivot take the
    rounded floating value guess[col]. Returns None if the equations are inconsistent."""
    rows = [dict(r) for r, _ in eqs]
    rhs = [b for _, b in eqs]
    pivots = []
    used = [False] * len(rows)
    for col in range(ncols):
        piv = None
        for k in range(len(rows)):
            if not used[k] and rows[k].get(col, 0) != 0:
                piv = k
                break
        if piv is None:
            continue
        used[piv] = True
        pv = rows[piv][col]
        rows[piv] = {c: v / pv for c, v in rows[piv].items()}
        rhs[piv] = rhs[piv] / pv
        for k in range(len(rows)):
            if k != piv and rows[k].get(col, 0) != 0:
                f = rows[k][col]
                for c, v in rows[piv].items():
                    nv = rows[k].get(c, 0) - f * v
                    if nv == 0:
                        rows[k].pop(c, None)
                    else:
                        rows[k][c] = nv
                rhs[k] -= f * rhs[piv]
        pivots.append((col, piv))
    for k in range(len(rows)):
        if not used[k] and not rows[k] and rhs[k] != 0:
            return None
    pivot_cols = {col for col, _ in pivots}
    sol = [None] * ncols
    for col in range(ncols):
        if col not in pivot_cols:
            g = guess[col]
            sol[col] = Fr(g).limit_denominator(10 ** 6) if abs(g) > 1e-13 else Fr(0)
    for col, k in pivots:
        sol[col] = rhs[k] - sum(v * sol[c] for c, v in rows[k].items() if c != col)
    for k in range(len(rows)):
        if not used[k] and rows[k]:
            if sum(v * sol[c] for c, v in rows[k].items()) != rhs[k]:
                return None
    return sol


def _selftest():
    ok = True
    # 1. max x + y s.t. x + 2y <= 4, 3x + y <= 6: optimum at (8/5, 6/5), value 14/5
    lp = LinearProgram()
    x, y = lp.var(), lp.var()
    lp.add_le({x: 1, y: 2}, 4)
    lp.add_le({x: 3, y: 1}, 6)
    lp.add_obj(x, 1)
    lp.add_obj(y, 1)
    v = lp.certified_max()
    print("max x + y s.t. x + 2y <= 4, 3x + y <= 6:", v, "(expected 14/5)")
    ok &= v == Fr(14, 5)
    # 2. fractional data: max x/3 + y/7 s.t. x/2 + y/5 <= 1/3, y <= 1: y = 1, then x = 4/15
    lp = LinearProgram()
    x, y = lp.var(), lp.var()
    lp.add_le({x: Fr(1, 2), y: Fr(1, 5)}, Fr(1, 3))
    lp.add_le({y: 1}, 1)
    lp.add_obj(x, Fr(1, 3))
    lp.add_obj(y, Fr(1, 7))
    v = lp.certified_max()
    exp = Fr(4, 45) + Fr(1, 7)
    print("fractional example:", v, "(expected", exp, ")")
    ok &= v == exp
    # 3. a degenerate program (many optimal duals)
    lp = LinearProgram()
    xs = [lp.var() for _ in range(4)]
    for i in range(4):
        lp.add_le({xs[i]: 1}, 1)
        lp.add_le({xs[i]: 1, xs[(i + 1) % 4]: 1}, 1)
        lp.add_obj(xs[i], 1)
    v = lp.certified_max()
    print("degenerate cycle example:", v, "(expected 2)")
    ok &= v == 2
    # 4. a wrong certificate is rejected
    lp = LinearProgram()
    x = lp.var()
    lp.add_le({x: 1}, 1)
    lp.add_obj(x, 1)
    rejected = lp._check([Fr(2)], [Fr(1)], [1]) is None and lp._check([Fr(1)], [Fr(1, 2)], [1]) is None
    print("infeasible primal point and infeasible dual point rejected:", rejected)
    ok &= rejected
    lp = LinearProgram()
    x, y = lp.var(), lp.var()
    lp.add_le({x: 1, y: 1}, 1)
    lp.add_obj(x, 1)
    neg = lp._check([Fr(2), Fr(-1)], [Fr(2)], [1, 0]) is None
    print("primal point with a negative coordinate rejected:", neg)
    ok &= neg
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    _selftest()
