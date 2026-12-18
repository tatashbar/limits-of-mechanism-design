"""Figure 2 (Section 6.3) and its data table data/ranking_gain.csv: the value of the fourth
message in the two-good example, as a function of the static cap b.

Instance of the numerical example after Corollary 6.3: n = m = 2, a = 1, c = 2, u = 1/4,
w = 1/2, p = 1/8 (B = c + u = 9/4, delta = 1/2). With h = 1 (k = 4) the value is Gamma(b) of
Corollary 6.3: z = min(1, b/a); Gamma = 0 for z <= 1/2; otherwise R = 2z - 1, C = b - a(1 - z),
s_0 = sqrt B/(sqrt B + sqrt(B + w)), s_* = min{1/2, max(s_0, (C/R - B)/w)} and
Gamma = p^2 w s_*(1 - s_*) min{R, C/(B + w s_*)}. Checked exactly (symbolic, with square roots):
the four pieces
    0                              for b <= 1/2,
    (2b - 1)(10 - 3 sqrt 11)/64    for 1/2 <= b <= 1,
    b (10 - 3 sqrt 11)/64          for 1 <= b <= b_* = sqrt(99)/4 = sqrt(B(B + w)),
    s(1 - s)/128, s = 2b - 9/2     for b_* <= b <= 5/2,
    1/512                          for b >= 5/2 = c + delta,
agree with the general formula at rational points of each piece and join continuously;
Gamma(3/4) = (10 - 3 sqrt 11)/128; in thousandths of raw surplus Gamma(1) = 0.7832, the kink at
b_* = 2.48747 has value 1.9482, the plateau is 1.953125. The curve is drawn from the pieces.

Writes paper/ranking_gain.pdf (black lines, no colour; byte-reproducible) and
data/ranking_gain.csv (caps b = j/200, j = 0..570, and the kink b_*; exact value and decimal).

Run from the repository root:  python3 -I -B code/figures/ranking_gain.py
Needs sympy and matplotlib. About 30 seconds.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT_PDF = os.path.join(ROOT, "paper", "ranking_gain.pdf")
OUT_CSV = os.path.join(ROOT, "data", "ranking_gain.csv")
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


R_ = sp.Rational
A, C, U, W, P = R_(1), R_(2), R_(1, 4), R_(1, 2), R_(1, 8)
B = C + U
S0 = sp.sqrt(B) / (sp.sqrt(B) + sp.sqrt(B + W))
KINK = sp.sqrt(B * (B + W))                      # = sqrt(99)/4
G1 = (10 - 3 * sp.sqrt(11)) / 64


def gamma_general(b):
    """Gamma(b) of Corollary 6.3 for the static cap b (exact)."""
    z = sp.Min(1, b / A)
    if z <= R_(1, 2):
        return sp.Integer(0)
    R = 2 * z - 1
    Cc = b - A * (1 - z)
    s = sp.Min(R_(1, 2), sp.Max(S0, (Cc / R - B) / W))
    return P ** 2 * W * s * (1 - s) * sp.Min(R, Cc / (B + W * s))


def gamma_pieces(b):
    if b <= R_(1, 2):
        return sp.Integer(0)
    if b <= 1:
        return (2 * b - 1) * G1
    if b <= KINK:
        return b * G1
    if b <= R_(5, 2):
        s = 2 * b - R_(9, 2)
        return s * (1 - s) / 128
    return R_(1, 512)


def gamma_float(b):
    """The same pieces in floating point (for drawing)."""
    g1 = (10 - 3 * 11 ** 0.5) / 64
    kink = 99 ** 0.5 / 4
    if b <= 0.5:
        return 0.0
    if b <= 1:
        return (2 * b - 1) * g1
    if b <= kink:
        return b * g1
    if b <= 2.5:
        s = 2 * b - 4.5
        return s * (1 - s) / 128
    return 1 / 512


def same(x, y):
    return sp.simplify(x - y) == 0


def main():
    check(sp.simplify(KINK - sp.sqrt(99) / 4) == 0 and sp.simplify(B + W * S0 - KINK) == 0,
          "b_* = B + w s_0 = sqrt(B(B + w)) = sqrt(99)/4")
    tests = [R_(1, 4), R_(1, 2), R_(3, 5), R_(3, 4), R_(9, 10), R_(1), R_(3, 2), R_(2), R_(12, 5), R_(249, 100),
             R_(124, 50), R_(5, 2), R_(13, 5), R_(3)]
    ok = all(same(gamma_general(b), gamma_pieces(b)) for b in tests)
    check(ok, "the general formula of Corollary 6.3 equals the four pieces at %d rational caps" % len(tests))
    for x in (R_(1, 2), R_(1), R_(5, 2)):
        lo = gamma_pieces(x)
        hi = gamma_pieces(x + R_(1, 10 ** 12))
        check(abs(float(hi - lo)) < 1e-11, "continuity at b = %s" % x)
    left_kink = KINK * G1
    s_k = 2 * KINK - R_(9, 2)
    right_kink = s_k * (1 - s_k) / 128
    check(sp.simplify(left_kink - right_kink) == 0, "the two pieces meet at b_*: (10 - 3 sqrt 11) sqrt(99)/256 = s(1-s)/128")
    check(sp.simplify(gamma_general(R_(3, 4)) - (10 - 3 * sp.sqrt(11)) / 128) == 0, "Gamma(3/4) = (10 - 3 sqrt 11)/128")
    vals = {"Gamma(1)": (1000 * G1, "0.7832"), "Gamma(b_*)": (1000 * left_kink, "1.9482"),
            "plateau": (1000 * R_(1, 512), "1.953125"), "b_*": (KINK, "2.4875")}
    for name, (v, printed) in vals.items():
        digits = len(printed.split(".")[1])
        check(abs(float(v) - float(printed)) <= 0.5 * 10 ** (-digits),
              "%s = %s (%s to %d decimals; values in thousandths except b_*)" % (name, sp.N(v, 10), printed, digits))

    caps = [R_(j, 200) for j in range(0, 571)]
    rows = [(b, gamma_pieces(b)) for b in caps] + [(KINK, gamma_pieces(KINK))]
    rows.sort(key=lambda r: float(r[0]))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["cap", "cap_exact", "gain_k4_minus_k3_exact", "gain_k4_minus_k3"])
        for b, g in rows:
            wr.writerow(["%.6f" % float(b), sp.sstr(b), sp.sstr(sp.expand(g)),
                         str(sp.N(g, 15))])
    print("wrote data/ranking_gain.csv (%d rows)" % len(rows))

    check(max(abs(gamma_float(float(b)) - float(g)) for b, g in rows) < 1e-15,
          "the floating-point pieces used for drawing agree with the exact values at every row of the table")
    xs = sorted(set([j * 2.85 / 2000 for j in range(2001)] + [2.47 + j * 0.04 / 400 for j in range(401)]
                    + [0.5, 1.0, float(KINK), 2.5]))
    ys = [1000 * gamma_float(x) for x in xs]
    marks = [(R_(1, 2), "1/2"), (R_(1), "1"), (KINK, "b*"), (R_(5, 2), "5/2")]
    plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.8), gridspec_kw={"width_ratios": [2.2, 1]})
    for axis, lo, hi in ((ax, 0, 2.85), (bx, 2.47, 2.51)):
        axis.plot(xs, ys, color="black", lw=1.5)
        for b, _ in marks:
            if lo <= float(b) <= hi:
                axis.plot([float(b)], [1000 * float(gamma_pieces(b))], marker="o", ms=3.5, color="black")
        axis.set_xlim(lo, hi)
        axis.set_xlabel("Payment cap b")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    ax.set_ylabel("Thousandths of raw surplus")
    ax.set_title("Gain from the fourth message", fontsize=10)
    ax.set_ylim(-0.1, 2.1)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5])
    bx.set_title("Near the plateau", fontsize=10)
    bx.set_ylim(1.938, 1.956)
    bx.set_yticks([1.94, 1.945, 1.95, 1.955])
    bx.set_xticks([2.47, 2.49, 2.51])
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print("wrote paper/ranking_gain.pdf")
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
