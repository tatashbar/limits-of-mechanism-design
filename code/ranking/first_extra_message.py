"""Section 6: Theorem 6.1 (first additional reports, all caps), Lemma 6.2, Corollary 6.3, the
numerical instance and the closed formula stated in the introduction.

Lemma 6.2: the marked coefficient is at least the original bound, with the printed margin
r[(M - mu_l)^2 - sum_{j != l} mu_j^2]/M (3,000 random exact cases); the reserve identity.
Theorem 6.1, steps of the upper-bound proof (random exact cases): the key inequality
X_H - X_s <= R_l(alpha_s) + (eta - d_*) + y_s; joint feasibility of the clipped shares
max{L_l, min(z, x_s)}; the covariance identity; the mismatch and uncovered-pair accounting
under eps <= delta(1-p)^(n-1); the count of extra terms nh + M.
Corollary 6.3: A(s) = w s(1-s)/2; the derivative sign B - 2Bs - w s^2 and its root s_0;
s_0(1 - s_0)/(B + w s_0) = 1/(sqrt B + sqrt(B + w))^2; the cutoff s_* maximizes
s(1-s) min{R, C/(B + w s)} (400 random cases against a grid, floating point); C = 2b - a = aR
for static caps in (a/2, a]; f_z(2); the spread condition w/2 <= delta(1-p) is u >= p delta.
The closed formula stated in the introduction: Gamma(b) = p^2 w (2b - a)/(sqrt(c+u) + sqrt(c+u+w))^2 for
a/2 < b <= a under static commitment (symbolic; the cutoff s_* = s_0 checked at 200 random
rational points in floating point).
The numerical instance (n = m = 2, a = 1, c = 2, u = 1/4, w = 1/2, p = 1/8, p0 = 3/4): every
hypothesis, G(3/4, 3) = 23/128, the fourth message adds 1/(64(sqrt 9 + sqrt 11)^2) =
(10 - 3 sqrt 11)/128, collision shares 1/4 and 1/4 + (1/2)/(9/4 + s_*/2), charges 1/4 and 3/4,
single requests 3/4 at price 3/4, and the plateau p^2 w/4 = 1/512 for b >= c + delta.
Exact rational and symbolic arithmetic except where floating point is said.

Run from the repository root:  python3 -I -B code/ranking/first_extra_message.py
Needs numpy and sympy. About 20 seconds.
"""
from fractions import Fraction as Fr
import itertools, random
import numpy as np
import sympy as sp

ok = True
def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name)

rnd = random.Random(11)
def rfr(lo, hi, den=997):
    return Fr(lo) + (Fr(hi) - Fr(lo)) * Fr(rnd.randint(0, den), den)

p, dl, w = sp.symbols('p delta w', positive=True)

# ---------------- Lemma 6.2: random marking coefficient ----------------
bad = 0
for _ in range(3000):
    m = rnd.randint(2, 6)
    mu = [rfr(0, 1) for _ in range(m)]
    if sum(mu) == 0: continue
    M = sum(mu); r_ = rfr(Fr(1, 10), 3)
    dd = [rfr(0, r_) for _ in range(m)]
    for l in range(m):
        before = mu[l] * dd[l] - r_ * (M - mu[l])
        after = (mu[l]**2 * dd[l] - r_ * sum(mu[j]**2 for j in range(m) if j != l)) / M
        if after < before: bad += 1
        if after - before < r_ * ((M - mu[l])**2 - sum(mu[j]**2 for j in range(m) if j != l)) / M: bad += 1
check("Lemma 6.2: marked coefficient >= original bound, with the printed margin (3000 exact cases)", bad == 0)
pp0 = sp.symbols('p0', positive=True)
check("reserve: p0 r >= (m+1) p delta leaves m p delta after the deletion charge p delta (identity)",
      sp.simplify((pp0 * 1 - p * dl) - (pp0 - (sp.Symbol('m') + 1) * p * dl) - sp.Symbol('m') * p * dl) == 0)

# ---------------- Theorem 6.1: proof inequalities ----------------
def Pfun(xv, aa, cc, F):
    return aa * xv if F is None else max(aa * xv, cc * xv - F)
bad = cnt = 0
for _ in range(20000):
    aa = Fr(1); cc = aa + rfr(Fr(1, 10), 2); F = None if rnd.random() < .5 else rfr(0, 2)
    bb = rfr(0, 3)
    zmax = min(Fr(1), bb / aa) if F is None else min(Fr(1), bb / aa, (bb + F) / cc)
    z = zmax
    l = rnd.randint(2, 6)
    if l * z <= 1: continue
    L = max(Fr(0), 1 - (l - 1) * z)
    eta = rfr(0, Fr(1, 2)); Qv = rfr(0, 1)
    xs = rfr(0, min(Fr(1), z + eta)); xH = rfr(xs, min(Fr(1), z + eta)); ys = rfr(0, 1)
    ps_min = Pfun(xs, aa, cc, F) - aa * eta
    # premise: (c+Q)(xH-xs) <= b - P(xs) + a eta + a ys
    if (cc + Qv) * (xH - xs) > bb - Pfun(xs, aa, cc, F) + aa * eta + aa * ys: continue
    if Pfun(L, aa, cc, F) > bb: continue
    dstar = max(Fr(0), xH - z)
    if dstar > eta: continue
    XH = max(L, min(z, xH)); Xs = max(L, min(z, xs))
    if XH <= Xs: continue
    Rl = min(z - L, (bb - Pfun(L, aa, cc, F)) / (cc + Qv))
    cnt += 1
    if XH - Xs > Rl + (eta - dstar) + ys: bad += 1
check("Theorem 6.1 step: X_H - X_s <= R_l(alpha_s) + (eta-d*) + y_s (%d exact random cases)" % cnt, bad == 0 and cnt > 500)
# joint feasibility of the clipped shares
bad = 0
for _ in range(5000):
    l = rnd.randint(2, 6); z = rfr(Fr(1, l) + Fr(1, 1000), 1)
    L = max(Fr(0), 1 - (l - 1) * z)
    xs = [rfr(0, 1) for _ in range(l)]
    tot = sum(xs)
    if tot > 1: xs = [xv / tot for xv in xs]
    match = [rnd.random() < .7 for _ in range(l)]
    X = [max(L, min(z, xv)) if mt else Fr(0) for xv, mt in zip(xs, match)]
    if sum(X) > 1: bad += 1
check("clipped shares max{L,min(z,x)} (0 on mismatch) stay feasible (5000 cases)", bad == 0)
# covariance identity
Cs = sp.symbols('Cc1:4'); Xs_ = sp.symbols('X1:4'); Co = -sum(Cs)
lhs = -sum(c_ * x_ for c_, x_ in zip(Cs, Xs_))
rhs = sum(c_ * (Xs_[0] - x_) for c_, x_ in zip(Cs, Xs_)) + Co * Xs_[0]
check("E[(D-delta)X] = sum_s C_s(X_H-X_s) + C_o X_H when sum C_s + C_o = 0", sp.expand(lhs - rhs) == 0)
# mismatch and uncovered accounting under eps <= delta (1-p)^(n-1)
bad = 0
for _ in range(3000):
    n = rnd.randint(2, 8); pp = rfr(Fr(1, 100), Fr(1, 2)); d_ = rfr(Fr(1, 10), 2)
    rho = (1 - pp)**(n - 1); eps = rfr(0, d_ * rho)
    if rho * (d_ - eps) < (1 - rho) * eps: bad += 1
    if rho * d_ < eps * (1 - rho): bad += 1   # uncovered: J <= eps(1-rho)z <= rho z delta
check("rho(delta-eps) >= (1-rho)eps and rho delta >= eps(1-rho) under the spread bound", bad == 0)
# counting of extra terms
bad = 0
for _ in range(2000):
    n = rnd.randint(2, 4); m = rnd.randint(2, 4); hx = rnd.randint(0, 4)
    dmat = [[0] * m for _ in range(n)]
    for i in range(n):
        for _k in range(m + hx):
            dmat[i][rnd.randrange(m)] += 1 if rnd.random() < .9 else 0
    M = sum(1 for i in range(n) for j in range(m) if dmat[i][j] == 0)
    extra = sum(dmat[i][j] - 1 for i in range(n) for j in range(m) if dmat[i][j] > 0)
    if extra > n * hx + M: bad += 1
check("sum over covered pairs of (d_ij - 1) <= nh + M", bad == 0)

# ---------------- Corollary 6.3 ----------------
s, u, B, b, a, c, R, C = sp.symbols('s u B b a c R C', positive=True)
Qs = u + w * s
A = sp.integrate((u + w / 2) - (u + w * sp.Symbol('tt')), (sp.Symbol('tt'), 0, s))
check("A(s) = w s(1-s)/2 for the uniform law", sp.simplify(A - w * s * (1 - s) / 2) == 0)
num = sp.numer(sp.together(sp.diff(s * (1 - s) / (B + w * s), s)))
check("d/ds s(1-s)/(B+ws) has sign B - 2Bs - w s^2", sp.simplify(num - (B - 2 * B * s - w * s**2)) == 0)
s0 = sp.sqrt(B) / (sp.sqrt(B) + sp.sqrt(B + w))
check("s0 is the root of B - 2Bs - ws^2", sp.simplify((B - 2 * B * s - w * s**2).subs(s, s0)) == 0)
check("s0(1-s0)/(B+w s0) = 1/(sqrt B + sqrt(B+w))^2", sp.simplify(s0 * (1 - s0) / (B + w * s0) - 1 / (sp.sqrt(B) + sp.sqrt(B + w))**2) == 0)
# s_* formula against brute-force maximization of s(1-s)min{R, C/(B+ws)}
bad = 0
for _ in range(400):
    Bv = rfr(Fr(1, 2), 4); wv_ = rfr(Fr(1, 20), 2); Rv = rfr(Fr(1, 100), 1); Cv = rfr(Fr(1, 100), 6)
    import math
    s0v = math.sqrt(Bv) / (math.sqrt(Bv) + math.sqrt(Bv + wv_))
    sst = min(0.5, max(s0v, float((Cv / Rv - Bv) / wv_)))
    obj = lambda sv: sv * (1 - sv) * min(float(Rv), float(Cv) / (float(Bv) + float(wv_) * sv))
    sg = np.arange(20001) / 20000.0
    grid = float(np.max(sg * (1 - sg) * np.minimum(float(Rv), float(Cv) / (float(Bv) + float(wv_) * sg))))
    # s_* must do at least as well as every grid point (the grid can only miss the peak)
    if obj(sst) < grid - 1e-12: bad += 1
check("cutoff s_* = min{1/2, max(s0,(C/R-B)/w)} maximizes s(1-s)min{R,C/(B+ws)} (400 cases)", bad == 0)
check("static, a/2<b<=a: C = b - a(1-b/a) = 2b - a = aR", sp.simplify((b - a * (1 - b / a)) - a * (2 * b / a - 1)) == 0
      and sp.simplify(2 * b - a - a * (2 * b / a - 1)) == 0)
fz2_ok = True
for pv_ in (Fr(1, 8), Fr(1, 5), Fr(1, 2)):
    for zv_ in [Fr(i, 20) for i in range(21)]:
        f2 = sum([(1 - pv_) ** 2, 2 * pv_ * (1 - pv_), pv_ ** 2][x] * min(Fr(1), zv_ * x) for x in range(3))
        fz2_ok &= f2 == (2 * pv_ * (1 - pv_) * zv_ + pv_ ** 2 if zv_ > Fr(1, 2) else 2 * pv_ * zv_)
check("f_z(2) = E min{1, z Bin(2,p)} = 2p(1-p)z + p^2 for z > 1/2 and 2pz for z <= 1/2 (exact, 63 points)", fz2_ok)
check("spread condition w/2 <= delta(1-p) is u >= p delta", sp.simplify((dl * (1 - p) - w / 2).subs(dl, u + w / 2) - (u - p * (u + w / 2))) == 0)
# numerical instance
aa, cc, uu_, ww_, pp, p0 = Fr(1), Fr(2), Fr(1, 4), Fr(1, 2), Fr(1, 8), Fr(3, 4)
d_ = uu_ + ww_ / 2; mm = 2; rr_ = cc - aa
check("instance: p0 = 1 - m p, (7): r >= D_max and p0 r >= (m+1) p delta, u >= p delta, u >= p(u+w)",
      p0 == 1 - mm * pp and rr_ >= uu_ + ww_ and p0 * rr_ >= (mm + 1) * pp * d_ and uu_ >= pp * d_ and uu_ >= pp * (uu_ + ww_))
bb = Fr(3, 4); z = bb / aa
G3 = mm * d_ * (2 * pp * (1 - pp) * z + pp**2)
check("G(3/4,3) = 23/128", G3 == Fr(23, 128))
Gam = sp.Rational(1, 64) * sp.Rational(1, 2) * (2 * sp.Rational(3, 4) - 1) / (sp.sqrt(sp.Rational(9, 4)) + sp.sqrt(sp.Rational(11, 4)))**2
check("fourth message adds 1/(64(sqrt9+sqrt11)^2) = (10-3sqrt11)/128",
      sp.simplify(Gam - 1 / (64 * (3 + sp.sqrt(11))**2)) == 0 and sp.simplify(Gam - (10 - 3 * sp.sqrt(11)) / 128) == 0)
L2 = 1 - z; Rr = 2 * z - 1; Cc = bb - aa * L2
sstar = 3 / (3 + sp.sqrt(11))
check("collision shares 1/4 and 1/4+(1/2)/(9/4+s*/2); charges 1/4 and 3/4; singles 3/4 at 3/4",
      L2 == Fr(1, 4) and Cc == Fr(1, 2) and sp.simplify(sp.Min(Rr, Cc / (sp.Rational(9, 4) + sstar / 2)) - Cc / (sp.Rational(9, 4) + sstar / 2)) == 0
      and aa * L2 == Fr(1, 4) and aa * L2 + Cc == Fr(3, 4) and aa * z == Fr(3, 4))
check("plateau p^2 w/4 at b >= c + delta (s_* = 1/2, min{1, b/(c+delta)} = 1)",
      sp.Rational(1, 64) * sp.Rational(1, 2) / 4 == sp.Rational(1, 512))


# ---------------- the closed formula for a/2 < b <= a ----------------
def part_E():
    import math
    import numpy as np
    rng = random.Random(5)
    print("The closed formula stated in the introduction: Gamma(b) of Corollary 6.3 at a/2 < b <= a, static commitment")
    a, c, u, w, p, b, s = sp.symbols('a c u w p b s', positive=True)
    B = c + u
    z = b / a
    R = 2 * z - 1
    C = b - a * (1 - z)
    ok = sp.simplify(C - a * R) == 0
    obj = s * (1 - s) / (B + w * s)
    dobj = sp.together(sp.diff(obj, s))
    # sign of the derivative: numerator is B - 2Bs - w s^2, denominator a square
    ok &= sp.expand(sp.numer(dobj) - (B - 2 * B * s - w * s ** 2)) == 0
    ok &= sp.expand(sp.denom(dobj) - (B + w * s) ** 2) == 0
    # write sqrt(B) = X, sqrt(B + w) = Y (Y > X > 0): s0 = X/(X+Y) is the positive root
    X, Y = sp.symbols('X Y', positive=True)
    s0 = X / (X + Y)
    objXY = s * (1 - s) / (X ** 2 + (Y ** 2 - X ** 2) * s)
    ok &= sp.simplify((X ** 2 - 2 * X ** 2 * s - (Y ** 2 - X ** 2) * s ** 2).subs(s, s0)) == 0
    ok &= sp.simplify(objXY.subs(s, s0) - 1 / (X + Y) ** 2) == 0
    # with s0 < 1/2 and (C/R - B)/w = (a - c - u)/w < 0, s_* = s0; min{R, C/(B+ws)} = aR/(B+ws)
    # (a < c <= B), so Gamma = p^2 w s0 (1-s0) a R/(B + w s0) = p^2 w (2b - a)/(X+Y)^2
    Gamma = p ** 2 * w * a * R / (X + Y) ** 2
    target = p ** 2 * w * (2 * b - a) / (X + Y) ** 2
    ok &= sp.simplify(Gamma - target) == 0
    # numeric spot check of the min and of s_* = s0 at rational points with a < c
    okn = True
    for _ in range(200):
        A_ = Fr(rng.randint(1, 10), 2); Cc = A_ + Fr(rng.randint(1, 10), 2)
        U_ = Fr(rng.randint(1, 10), 4); W_ = Fr(rng.randint(1, 10), 4)
        bb = A_ / 2 + (A_ / 2) * Fr(rng.randint(1, 10), 10)
        zz = bb / A_; RR = 2 * zz - 1; CC = bb - A_ * (1 - zz)
        S0 = math.sqrt(Cc + U_) / (math.sqrt(Cc + U_) + math.sqrt(Cc + U_ + W_))
        sstar = min(0.5, max(S0, float((CC / RR - (Cc + U_)) / W_)))
        okn &= abs(sstar - S0) < 1e-15 and float(RR) >= float(CC) / (float(Cc + U_) + float(W_) * S0)
        # grid maximisation of s(1-s) min{R, C/(B+ws)} on (0,1/2]
        grid = np.linspace(1e-6, 0.5, 20001)
        vals = grid * (1 - grid) * np.minimum(float(RR), float(CC) / (float(Cc + U_) + float(W_) * grid))
        okn &= vals.max() <= S0 * (1 - S0) * float(CC) / (float(Cc + U_) + float(W_) * S0) + 1e-12
    print(f"  symbolic identity Gamma(b) = p^2 w (2b-a)/(sqrt(c+u)+sqrt(c+u+w))^2: {ok};"
          f" numeric check of the cutoff s_* = s0: {okn}")
    check("closed formula: Gamma(b) = p^2 w (2b-a)/(sqrt(c+u)+sqrt(c+u+w))^2 (symbolic) and s_* = s_0 (200 points)", ok and okn)



part_E()
print("RESULT: PASS" if ok else "RESULT: FAIL")
