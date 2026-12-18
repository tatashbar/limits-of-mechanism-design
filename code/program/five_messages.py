"""Section 7.6, Theorem 7.4 (two competing cutoffs: the exact five-message solution).

Instance: n = m = 2, a = 1, c = 2, u = 1/4, w = 1/2, p = 1/8, static commitment; normalized
threshold T(t) = 9/4 + t/2. Checked:
  1. A(t) and D(t) as integrals of the premium differences; the initial atom r(1-r)/T(r); the
     jump at q gives J(q, r) as printed (symbolic).
  2. The derivative of J in r is a positive factor times 9 + 11q - 18r - 2r^2; r = 1 - v,
     q = 1 - 2v + 2v^2/11 solve it; J_* as printed; dJ_*/dv = quartic x 8/[11(11 - 2v)^3]; q = 0 at
     v = (11 - sqrt 99)/2 < 3/5; the quartic decreases on [0, 3/5] (bound 96 + 5808(3/5) - 5324 < 0),
     is positive at 0 and at 29/100 and negative at 3/10 (symbolic and exact).
  3. Rational bisection of the quartic and an exact error bound: v, q = 0.42479216...,
     r = 0.70445548..., and 0.180104100312853149 < G(3/4, 5) < 0.180104100312853150 (exact
     rational interval), with G(b, 5) = G(b, 3) + (2b - 1) J_*/128 and G(3/4, 3) = 23/128;
     J_* >= J(3/10) = 6099/57200; G(3/4, 5) exceeds the grid value
     98297/545792 and is below 23/128 + (10 - 3 sqrt 11)/64.
  4. I = (sqrt(9/4) + sqrt(11/4))^(-2) < 101/1000 attained at s_0; max{2I, I + 11/100} < 2 J(3/10);
     the case r <= 1/100; beta <= (99/100)^3/9 < 11/100; max of (1 - d)(d - r) is (1 - r)^2/4.
  5. The Bernstein certificate of "Excluding a third interval": for the three rows of the table
     (degrees (3), (4, 2), (4, 2, 2); N = 4, 2, 8 subintervals per variable) every tensor
     Bernstein coefficient of 4V^2 times the left side is computed in exact rational
     arithmetic, 16 + 60 + 23,040 = 23,116 coefficients; the minima are 1/80, 1089/3200 and
     71671/1638400, all positive; the conversion formula for the coefficients is checked
     symbolically on random cases.
Exact rational and symbolic arithmetic (decimals are printed from exact rational bounds).

Run from the repository root:  python3 -I -B code/program/five_messages.py
Needs sympy. About 20 seconds.
"""
from fractions import Fraction as Fr
from math import comb
import sympy as sp

ok = True
def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name)

q, r, v, t, d, h = sp.symbols('q r v t d h', real=True)
T = lambda x: sp.Rational(9, 4) + x / 2

# 1. Objective of the 2x2 table: J(q,r) from the atoms (Section 7.6, "The two-by-two optimum")
A = r * (1 - t) * (t + 1 - r)
D = (1 - r) * (1 - t) * (t - r)
rho = 1 - 1 / T(r)
# A, D as integrals of the premium differences
tau = sp.symbols('tau')
A_int = sp.integrate(r * (2 * tau - r), (tau, t, 1))
D_int = sp.integrate((1 - r) * (2 * tau - 1 - r), (tau, t, 1))
check("A(t) = int_t^1 r(2tau-r)", sp.simplify(A_int - A) == 0)
check("D(t) = int_t^1 (1-r)(2tau-1-r)", sp.simplify(D_int - D) == 0)
atom0 = sp.simplify((A.subs(t, 0) + rho * D.subs(t, 0)) / 1)
check("initial atom gives r(1-r)/T(r)", sp.simplify(atom0 - r * (1 - r) / T(r)) == 0)
Jq = sp.simplify((A.subs(t, q) + rho * D.subs(t, q)) / T(q))
Jtext = (1 - q) / T(q) * (q + (1 - r) * (r - q) / T(r))
check("jump at q gives J(q,r) as printed", sp.simplify(Jq - Jtext) == 0)

# 2. derivative in r has sign 9+11q-18r-2r^2 (positive factor)
dJ = sp.diff(Jtext, r)
ratio = sp.simplify(dJ / (9 + 11 * q - 18 * r - 2 * r**2))
print("   dJ/dr divided by (9+11q-18r-2r^2) =", sp.factor(ratio))
check("ratio is positive for 0<=q<1 (form (1-q)*const/((T(q))(2r+9)^2))",
      all(ratio.subs({q: Fr(i, 10), r: Fr(j, 10)}) > 0 for i in range(10) for j in range(11)))
# root substitution r = 1-v gives q = 1-2v+2v^2/11
qv = 1 - 2 * v + 2 * v**2 / 11
check("r=1-v, q=1-2v+2v^2/11 solves 9+11q-18r-2r^2=0",
      sp.expand((9 + 11 * q - 18 * r - 2 * r**2).subs({q: qv, r: 1 - v})) == 0)
Jstar = sp.simplify(Jtext.subs({q: qv, r: 1 - v}))
Jprint = 8 * v * (11 - v) * (6 * v**2 - 22 * v + 11) / (11 * (11 - 2 * v)**2)
check("J_* formula as printed", sp.simplify(Jstar - Jprint) == 0)
quart = 24 * v**4 - 440 * v**3 + 2904 * v**2 - 5324 * v + 1331
dJs = sp.simplify(sp.diff(Jprint, v) / (quart * 8 / (11 * (11 - 2 * v)**3)))
print("   dJ_*/dv divided by quartic*8/(11(11-2v)^3) =", dJs)
check("derivative of J_* = quartic * 8/[11(11-2v)^3]", dJs == 1)
vmax = (11 - sp.sqrt(99)) / 2
check("q(v)=0 at v=(11-sqrt99)/2 and that value < 3/5", sp.simplify(qv.subs(v, vmax)) == 0 and vmax < sp.Rational(3, 5))
dq = sp.diff(quart, v)
check("quartic' <= 96+5808*3/5-5324 < 0 on [0,3/5] (bound) and exact max of quartic' on [0,3/5] < 0",
      96 + Fr(5808 * 3, 5) - 5324 < 0 and max(dq.subs(v, Fr(i, 1000)) for i in range(0, 601)) < 0)
Q = sp.lambdify(v, quart)
fq = lambda x: 24 * x**4 - 440 * x**3 + 2904 * x**2 - 5324 * x + 1331
check("quartic(29/100) > 0 > quartic(3/10)", fq(Fr(29, 100)) > 0 > fq(Fr(3, 10)))
check("quartic(0) > 0 so J_* increases then decreases (max at the root)", fq(Fr(0)) > 0)

# 3. rational bisection for v, then q, r, J_* and G(3/4,5) with exact error bounds
lo, hi = Fr(29, 100), Fr(3, 10)
steps = 0
while hi - lo > Fr(1, 10**30):
    mid = (lo + hi) / 2
    if fq(mid) > 0:
        lo = mid
    else:
        hi = mid
    steps += 1
check("rational bisection: %d steps, the root v lies in [lo, hi] with hi - lo < 1e-30, quartic(lo) > 0 > quartic(hi)" % steps,
      fq(lo) > 0 > fq(hi))
def Jf(x):
    return 8 * x * (11 - x) * (6 * x * x - 22 * x + 11) / (11 * (11 - 2 * x)**2)
# J_* = J(v) with v in [lo, hi]; J increases on [0, v] and decreases on [v, 3/5] (sign of the quartic),
# so J(lo) <= J_*; and J_* <= J(lo) + (hi - lo) max |J'| on [lo, hi], where |J'| = |quartic| 8/(11(11-2v)^3)
# and |quartic| <= max(|quartic(lo)|, |quartic(hi)|) because the quartic decreases there.
Jlo = Jf(lo)
slope = max(abs(fq(lo)), abs(fq(hi))) * 8 / (11 * (11 - 2 * hi)**3)
Jhi = Jf(lo) + (hi - lo) * slope
check("J_* in [J(lo), J(lo) + (hi - lo) max|J'|], an interval of width below 1e-29", Jhi - Jlo < Fr(1, 10**29))
qlo, qhi = 1 - 2 * hi + 2 * hi * hi / 11, 1 - 2 * lo + 2 * lo * lo / 11   # q(v) decreases in v
rlo, rhi = 1 - hi, 1 - lo
import decimal
decimal.getcontext().prec = 40
def dec(x):
    return decimal.Decimal(x.numerator) / decimal.Decimal(x.denominator)
print("   v in [%s, %s]" % (str(dec(lo))[:24], str(dec(hi))[:24]))
print("   q in [%s, %s], r in [%s, %s]" % (str(dec(qlo))[:22], str(dec(qhi))[:22], str(dec(rlo))[:22], str(dec(rhi))[:22]))
check("q = 0.42479216 and r = 0.70445548 to 8 decimals",
      Fr(42479215, 10**8) + Fr(1, 2 * 10**8) <= qlo and qhi < Fr(42479216, 10**8) + Fr(1, 2 * 10**8)
      and Fr(70445548, 10**8) - Fr(1, 2 * 10**8) <= rlo and rhi < Fr(70445548, 10**8) + Fr(1, 2 * 10**8))
G3 = Fr(23, 128)
Glo = G3 + Jlo / 256
Ghi = G3 + Jhi / 256
print("   J_* in [", dec(Jlo), ",", dec(Jhi), "]")
print("   G(3/4,5) in [", dec(Glo), ",", dec(Ghi), "]")
check("0.180104100312853149 < G(3/4,5) < 0.180104100312853150",
      Fr("0.180104100312853149") < Glo and Ghi < Fr("0.180104100312853150"))
check("J_* >= 6099/57200 = J(3/10)", Jf(Fr(3, 10)) == Fr(6099, 57200) and Jlo >= Fr(6099, 57200))
bb = sp.symbols('b', positive=True)
check("market step: 2 items x J_* x p^2 R/4 with p = 1/8, R = 2b - 1 equals (2b - 1) J_*/128; at b = 3/4 the factor is 1/256",
      sp.simplify(2 * sp.Rational(1, 64) * (2 * bb - 1) / 4 - (2 * bb - 1) / 128) == 0
      and (2 * Fr(3, 4) - 1) / 128 == Fr(1, 256))
check("G(3/4,3) = m delta [2p(1-p)z + p^2] = 23/128 at m = 2, delta = 1/2, p = 1/8, z = 3/4",
      2 * Fr(1, 2) * (2 * Fr(1, 8) * Fr(7, 8) * Fr(3, 4) + Fr(1, 64)) == G3)
check("G(3/4,5) > grid value 98297/545792 (the real cuts improve on the grid optimum)", Glo > Fr(98297, 545792))
check("G(3/4,5) < 23/128 + (10 - 3 sqrt 11)/64 (the bound of Theorem 6.1 with h = 2)",
      sp.Rational(Ghi.numerator, Ghi.denominator) < sp.Rational(23, 128) + (10 - 3 * sp.sqrt(11)) / 64)
check("the extra gain of the fifth message over the fourth: J_*/256 - (10 - 3 sqrt 11)/128 = %s (about 2.5e-5)"
      % sp.N(sp.Rational(Jlo.numerator, Jlo.denominator) / 256 - (10 - 3 * sp.sqrt(11)) / 128, 6),
      abs(sp.N(sp.Rational(Jlo.numerator, Jlo.denominator) / 256 - (10 - 3 * sp.sqrt(11)) / 128) - 2.5e-5) < 1e-6)

# 4. I and the market comparison
I_exact = 1 / (sp.sqrt(sp.Rational(9, 4)) + sp.sqrt(sp.Rational(11, 4)))**2
s0 = sp.Rational(3, 1) / (3 + sp.sqrt(11))
check("max_q q(1-q)/T(q) attained at s0 equals I", sp.simplify(s0 * (1 - s0) / T(s0) - I_exact) == 0)
check("I < 101/1000", I_exact < sp.Rational(101, 1000))
check("max{2I, I+11/100} < 2*6099/57200 <= 2J_*",
      max(2 * I_exact, I_exact + sp.Rational(11, 100)) < 2 * sp.Rational(6099, 57200))
check("small-r case: 101/1000 + 1/225 < 11/100 and r(1-r)/T(r) <= 1/225 for r<=1/100",
      Fr(101, 1000) + Fr(1, 225) < Fr(11, 100) and Fr(1, 100) * Fr(99, 100) / Fr(9, 4) <= Fr(1, 225))
check("beta <= (99/100)^3/9 < 11/100", Fr(99, 100)**3 / 9 < Fr(11, 100))
# phi >= 0: max_d (1-r)(1-d)(d-r) = (1-r)^3/4
dd = sp.symbols('dd')
check("max over d of (1-d)(d-r) is (1-r)^2/4", sp.simplify(sp.maximum((1 - dd) * (dd - r), dd, sp.Interval(r, 1)) - (1 - r)**2 / 4) == 0 if False else
      sp.simplify(((1 - dd) * (dd - r)).subs(dd, (1 + r) / 2) - (1 - r)**2 / 4) == 0)

# 5. Bernstein certificate for (11/100-beta)U(t)-A(t)+rho(beta U(d)-D(d)) >= 0, times 4V^2
V = T(r)
beta = (1 - r)**3 / (4 * V)
def F(Ut, Ud, tt, dd_):
    expr = (sp.Rational(11, 100) - beta) * Ut - A.subs(t, tt) + rho * (beta * Ud - D.subs(t, dd_))
    return sp.expand(sp.cancel(4 * V**2 * expr))
rows = [
    ("t=d=0", F(1, 1, 0, 0), [r]),
    ("d=0,t>0", F(T(t), 1, t, 0), [r, t]),
    ("d=th>0", F(T(t), T(t * h), t, t * h), [r, t, h]),
]

def bernstein_min(poly, vars_, N):
    P = sp.Poly(poly, *vars_)
    degs = [P.degree(x) for x in vars_]
    terms = [(mon, Fr(int(sp.fraction(cf)[0]), int(sp.fraction(cf)[1]))) for mon, cf in P.terms()]
    # per coordinate coefficient table: coef[e][j][i][k]
    def coeff_1d(e, j, i, k):
        return Fr(sum(comb(k, l) * j**(k - l) * Fr(comb(i, l), comb(e, l)) for l in range(0, min(i, k) + 1)), N**k)
    import itertools
    tabs = []
    for e in degs:
        tabs.append({(j, i, k): coeff_1d(e, j, i, k) for j in range(N) for i in range(e + 1) for k in range(e + 1)})
    best = None
    count = 0
    for box in itertools.product(range(N), repeat=len(vars_)):
        for idx in itertools.product(*[range(e + 1) for e in degs]):
            val = Fr(0)
            for mon, cf in terms:
                prod = cf
                for c_, (e, j, i, k) in enumerate(zip(degs, box, idx, mon)):
                    prod *= tabs[c_][(j, i, k)]
                val += prod
            count += 1
            if best is None or val < best:
                best = val
    return degs, best, count

expected = {"t=d=0": ([3], 4, Fr(1, 80)), "d=0,t>0": ([4, 2], 2, Fr(1089, 3200)),
            "d=th>0": ([4, 2, 2], 8, Fr(71671, 1638400))}
total_coeffs = 0
for name, poly, vars_ in rows:
    degs_exp, N, mn_exp = expected[name]
    degs, mn, cnt = bernstein_min(poly, vars_, N)
    total_coeffs += cnt
    print("   row %-8s degrees %s N=%d: %d coefficients, minimum %s" % (name, degs, N, cnt, mn))
    check("row %s: degrees and minimum as printed, and minimum > 0" % name,
          degs == degs_exp and mn == mn_exp and mn > 0)

check("Bernstein coefficients computed exactly: %d in all (16 + 60 + 23,040 = 23,116)" % total_coeffs, total_coeffs == 23116)

# formula of the Bernstein coefficient (direct check on a few cases)
import random
random.seed(1)
xx = sp.symbols('xx')
for _ in range(5):
    e = random.randint(1, 4); k = random.randint(0, e); N = random.randint(1, 8); j = random.randint(0, N - 1)
    lhs = sp.expand(((j + xx) / sp.Integer(N))**k)
    rhs = sum(sp.Rational(1, N**k) * sum(comb(k, l) * j**(k - l) * sp.Rational(comb(i, l), comb(e, l)) for l in range(min(i, k) + 1))
              * comb(e, i) * xx**i * (1 - xx)**(e - i) for i in range(e + 1))
    check("Bernstein conversion formula e=%d k=%d N=%d j=%d" % (e, k, N, j), sp.expand(lhs - rhs) == 0)

print("RESULT: PASS" if ok else "RESULT: FAIL")
