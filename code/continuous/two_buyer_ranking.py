"""Sections 5.3 and 5.4: Theorem 5.4 (two buyers, all alphabet sizes), the remark after it,
and Proposition 5.5 (exactly when the first extra ranking message helps).

Theorem 5.4: the increments of H (p delta, p(1-p) delta, p^2 w/8, then decreasing), the third
below the second when p <= 1/2 and u >= p(u + w) (2,000 random exact cases); the loss
w h^3/6 on a square of side h with a fixed winner and the full-information collision value
delta + w/6; the interleaved rule with s - 1 equal pieces loses exactly w/(6(s-1)^2) for
s = 2..11; on 300 random exact cut placements with the best fixed decision per cell no
interval reports lose less than w/(6(s-1)^2); the large-cap prices (a for a lone request or
when all own intervals win, otherwise the full value at the lower end of the first winning
interval) are dominant and individually rational on an exact grid of 41 quantiles for
s = 2..9 (a = 1, c = 2, u = 1/4, w = 1/2); balanced counts maximize sum_j H(s_j) and split into
k - 1 marks per buyer (m = 2..4, k = 1..5); the remark: 2(H(3) - H(2)) = p^2 w/4; the routing
step (1-p)u - p w = u - p(u + w).
Proposition 5.5: the one-report construction on four instances (n = 3, 3, 4, 2): both prices
within the cap, the high price at least P(y + h), the threshold at D_1 = delta, participation,
false targets, the other shares in [0, z], and the gain h E|D_1 - delta| (= h w/4 for a
uniform premium).
Exact rational and symbolic arithmetic. The theorem concerns continuous premia; its proof is
in the text and this program tests its steps.

Run from the repository root:  python3 -I -B code/continuous/two_buyer_ranking.py
Needs sympy. About 5 seconds.
"""
from fractions import Fraction as Fr
import itertools, random
import sympy as sp

ok = True
def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name)

rnd = random.Random(11)
def rfr(lo, hi, den=997):
    return Fr(lo) + (Fr(hi) - Fr(lo)) * Fr(rnd.randint(0, den), den)

# ---------------- Theorem 5.4 ----------------
p, dl, w = sp.symbols('p delta w', positive=True)
def H(s):
    if s == 0: return 0
    if s == 1: return p * dl
    return (2 * p - p**2) * dl + p**2 * w / 6 * (1 - sp.Rational(1, (s - 1)**2))
check("H(1)-H(0)=p delta, H(2)-H(1)=p(1-p)delta, H(3)-H(2)=p^2 w/8",
      sp.simplify(H(1) - H(0) - p * dl) == 0 and sp.simplify(H(2) - H(1) - p * (1 - p) * dl) == 0
      and sp.simplify(H(3) - H(2) - p**2 * w / 8) == 0)
check("increments of H decrease for s>=2: 1/(s-1)^2-1/s^2 decreasing (s=2..200)",
      all(Fr(1, (s - 1)**2) - Fr(1, s**2) > Fr(1, s**2) - Fr(1, (s + 1)**2) for s in range(2, 200)))
# third increment below the second when p<=1/2, w<2delta
bad = 0
for _ in range(2000):
    pp = rfr(0, Fr(1, 2)); uu = rfr(0, 3); ww = rfr(0, 3)
    if pp == 0 or uu == 0 or ww == 0: continue
    if uu < pp * (uu + ww): continue
    d_ = uu + ww / 2
    if not (pp**2 * ww / 8 <= pp * (1 - pp) * d_): bad += 1
check("p^2 w/8 <= p(1-p)delta under the hypotheses (2000 random exact cases)", bad == 0)
x, y, hh = sp.symbols('x y h', nonnegative=True)
tri = sp.integrate(sp.integrate(y - x, (y, x, hh)), (x, 0, hh))
check("loss on a square of side h with a fixed winner: w h^3/6", sp.simplify(tri - hh**3 / 6) == 0)
check("full-information collision value delta + w/6: E max of two U[0,1] is 2/3",
      sp.integrate(sp.integrate(sp.Max(x, y), (x, 0, 1)), (y, 0, 1)) == sp.Rational(2, 3))

def rect_pos_int(x0, x1, y0, y1):
    """exact int_{x0}^{x1} int_{y0}^{y1} (y-x)_+ dy dx for rationals"""
    # integrate g(x) = int_{y0}^{y1} (y-x)_+ dy, piecewise in x
    def G(xv):  # int_{y0}^{y1} (y-xv)_+ dy
        if xv <= y0: return (y1 - y0) * ((y0 + y1) / 2 - xv)
        if xv >= y1: return Fr(0)
        return (y1 - xv)**2 / 2
    # g is quadratic on pieces split by y0, y1: integrate exactly by Simpson on each piece
    pts = sorted(set([x0, x1] + [v for v in (y0, y1) if x0 < v < x1]))
    tot = Fr(0)
    for lo, hi in zip(pts, pts[1:]):
        tot += (hi - lo) * (G(lo) + 4 * G((lo + hi) / 2) + G(hi)) / 6
    return tot

def interleaved(s):
    """total marks s>=2: returns interval lists of the two buyers and the exact loss/w"""
    S = s - 1
    cuts = [Fr(k, S) for k in range(1, S)]
    s1, s2 = (s + 1) // 2, s // 2
    c1 = cuts[0::2]; c2 = cuts[1::2]   # buyer with more marks starts
    I1 = list(zip([Fr(0)] + c1, c1 + [Fr(1)])); I2 = list(zip([Fr(0)] + c2, c2 + [Fr(1)]))
    assert len(I1) == s1 and len(I2) == s2
    loss = Fr(0)
    for (a0, a1) in I1:
        for (b0, b1) in I2:
            m1, m2 = (a0 + a1) / 2, (b0 + b1) / 2
            if m1 >= m2:   # buyer 1 wins: loss when buyer 2's value exceeds
                loss += rect_pos_int(a0, a1, b0, b1)
            else:
                loss += rect_pos_int(b0, b1, a0, a1)
    return I1, I2, loss
good = True
for s in range(2, 12):
    I1, I2, loss = interleaved(s)
    good &= (loss == Fr(1, 6 * (s - 1)**2))
check("interleaved rule with s-1 equal pieces loses exactly w/(6(s-1)^2), s=2..11", good)
# no other cut placement beats the bound: random cuts, best decision per cell
worse = 0
for _ in range(300):
    s1, s2 = rnd.randint(1, 4), rnd.randint(1, 4)
    c1 = sorted(rfr(0, 1) for _ in range(s1 - 1)); c2 = sorted(rfr(0, 1) for _ in range(s2 - 1))
    I1 = list(zip([Fr(0)] + c1, c1 + [Fr(1)])); I2 = list(zip([Fr(0)] + c2, c2 + [Fr(1)]))
    loss = Fr(0)
    for (a0, a1) in I1:
        for (b0, b1) in I2:
            loss += min(rect_pos_int(a0, a1, b0, b1), rect_pos_int(b0, b1, a0, a1))
    if s1 + s2 >= 2 and loss < Fr(1, 6 * (s1 + s2 - 1)**2): worse += 1
check("random interval reports (300 exact cases) never lose less than w/(6(s-1)^2)", worse == 0)

# DSIC of the large-cap prices (Theorem 5.4 implementation), exact on a quantile grid
def dsic_interleaved(s, cc, uu, ww, aa):
    I1, I2, _ = interleaved(s)
    for me, them in ((I1, I2), (I2, I1)):
        for J in them:
            mJ = (J[0] + J[1]) / 2
            win = [((I[0] + I[1]) / 2 > mJ) or ((I[0] + I[1]) / 2 == mJ and me is I1) for I in me]
            # winning set terminal
            first = next((i for i, wv in enumerate(win) if wv), None)
            if first is not None and not all(win[first:]): return False
            if all(win): price = aa
            elif first is None: price = None
            else: price = cc + uu + ww * me[first][0]
            for k in range(0, 41):
                qv = Fr(k, 40)
                val = cc + uu + ww * qv
                utils = [(val - price) if wv else Fr(0) for wv in win]
                mine = next(i for i, I in enumerate(me) if I[0] <= qv <= I[1])
                if utils[mine] < max(utils) or utils[mine] < 0: return False
    return True
check("large-cap prices of Theorem 5.4 are dominant and IR for s=2..9 (exact grid, a=1,c=2,u=1/4,w=1/2)",
      all(dsic_interleaved(s, Fr(2), Fr(1, 4), Fr(1, 2), Fr(1)) for s in range(2, 10)))

# balancing: optimal over all count vectors, and split feasible with k-1 marks each
pv, dv, wv = Fr(1, 8), Fr(1, 2), Fr(1, 2)
Hn = lambda s: sp.sympify(H(s)).subs({p: pv, dl: dv, w: wv})
Hv = {s: Fr(str(sp.nsimplify(Hn(s)))) for s in range(0, 16)}
good = True
for m in range(2, 5):
    for k in range(1, 6):
        tot = 2 * (k - 1)
        best = max(sum(Hv[s] for s in vec) for vec in itertools.product(range(tot + 1), repeat=m) if sum(vec) <= tot)
        l, e = divmod(tot, m)
        bal = [l + 1] * e + [l] * (m - e)
        good &= (sum(Hv[s] for s in bal) == best)
        # alternate the odd excess
        b1 = b2 = 0; turn = 0
        for s in bal:
            b1 += s // 2; b2 += s // 2
            if s % 2:
                if turn == 0: b1 += 1
                else: b2 += 1
                turn ^= 1
        good &= (b1 == k - 1 and b2 == k - 1)
check("balanced counts maximize sum H(s_j) and split into k-1 marks per buyer (m=2..4, k=1..5)", good)
check("m+1 -> m+2 messages adds 2(H(3)-H(2)) = p^2 w/4", sp.simplify(2 * (H(3) - H(2)) - p**2 * w / 4) == 0)
# routing step: (1-p)u - p w >= 0 iff u >= p(u+w)
uu = sp.symbols('u', positive=True)
check("(1-p)u - p w = u - p(u+w)", sp.expand((1 - p) * uu - p * w - (uu - p * (uu + w))) == 0)

# ---------------- Proposition 5.5: the one-report construction ----------------
# instance: n=3, m=2, static P(x)=a x, a=1, c=2, D ~ U[u,u+w], z in (1/3,1]
for (nn, bb) in [(3, Fr(1, 2)), (3, Fr(9, 10)), (4, Fr(3, 10)), (2, Fr(3, 5))]:
    aa, cc, uu_, ww_ = Fr(1), Fr(2), Fr(1, 4), Fr(1, 2)
    d_ = uu_ + ww_ / 2
    z = min(Fr(1), bb / aa); yv = Fr(1, nn)
    hmax = min(yv, z - yv, (bb - aa * yv) / (2 * (cc + d_)))
    hv = hmax / 2
    lowp, highp = aa * (yv - hv), aa * (yv - hv) + 2 * hv * (cc + d_)
    good = highp <= bb and highp >= aa * (yv + hv) and yv + hv / (nn - 1) <= z and yv - hv / (nn - 1) >= 0
    # threshold: high minus low utility = 2h(c+D) - 2h(c+delta)
    for k in range(0, 21):
        D = uu_ + ww_ * Fr(k, 20)
        ul = (cc + D) * (yv - hv) - lowp; uh = (cc + D) * (yv + hv) - highp
        good &= ul >= 0 and ((uh >= ul) == (D >= d_))
        # false target: value at most a
        good &= aa * (yv + hv) - highp <= 0 and aa * (yv - hv) - lowp <= 0
    # exact gain over equal shares: E[h(D-delta)sgn] = h E|D-delta| = h w/4 for uniform
    Dsym = sp.symbols('D')
    gain = sp.integrate((hv if True else 0) * sp.Abs(Dsym - d_) / ww_, (Dsym, uu_, uu_ + ww_))
    good &= sp.nsimplify(gain) == hv * ww_ / 4
    check("Prop 5.5 construction n=%d b=%s: caps, Lipschitz price, threshold at delta, IR, gain h E|D-delta|" % (nn, bb), good)

print("RESULT: PASS" if ok else "RESULT: FAIL")
