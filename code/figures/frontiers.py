"""Figure 1 (Section 3.2) and its data table data/frontiers.csv.

Left panel: the extra value of three messages over two in the binary example of Section 2.3
(iid uniform types, a = 1/2, raw surplus) as a function of t = b/a. From Theorem 2.2
(Section 2.2) with Delta = 1/2, d = 1/16, h = 1/8 it is
    2 Delta [min{d, h(1-t)} - d(1-t)] = (min{1, 2(1-t)} - (1-t))/16,
that is t/16 on [0, 1/2] and (1-t)/16 on [1/2, 1], with peak 1/32 at t = 1/2; at t = 0, 1/4, 1/2,
3/4, 1 it equals the difference of the columns k = 3 and k = 2 of the table of Section 2.3,
whose entries are certified in code/binary/certificate_table.py.
Right panel: the interaction term (6) of Section 3.2,
    I(t) = m f_t(n) - B_n(K, t) - {m f_1(n) - B_n(K, 1)},
for m = 2, n = 10, k = 2 (K = 1), p = 1/4: I(0) < 0, I(1/2) = p(5q^4 - 10q^9) = 108945/524288 > 0
(q = 3/4), I(1) = 0. Both curves are linear between the breakpoints t = 0, 1/10, 1/9, ..., 1/2, 1
(f_t(l) is linear in t between consecutive points 1/j, j <= l); this is checked exactly at
eight points of every segment. All values are exact fractions.

Writes paper/frontiers.pdf (black and grey lines, no colour; byte-reproducible) and
data/frontiers.csv (the two curves at the breakpoints, exact and decimal).

Run from the repository root:  python3 -I -B code/figures/frontiers.py
Needs matplotlib. About 10 seconds.
"""
import csv
import math
import os
import sys
from fractions import Fraction as Fr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT_PDF = os.path.join(ROOT, "paper", "frontiers.pdf")
OUT_CSV = os.path.join(ROOT, "data", "frontiers.csv")
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


# ---------------------------------------------------------------- left panel
A, DELTA, D, H = Fr(1, 2), Fr(1, 2), Fr(1, 16), Fr(1, 8)


def third_message_gain(t):
    """Loss with two messages minus loss with three (Theorem 2.2), raw surplus."""
    return 2 * DELTA * (min(D, H * (1 - t)) - D * (1 - t))


# ---------------------------------------------------------------- right panel
M, N, K, P = 2, 10, 1, Fr(1, 4)


def f(z, l):
    return sum(math.comb(l, x) * P ** x * (1 - P) ** (l - x) * min(Fr(1), z * x) for x in range(l + 1))


def Bcal(u, k, z):
    l, e = divmod(u * k, M)
    return (M - e) * f(z, l) + (e * f(z, l + 1) if e else 0)


def interaction(t):
    return M * f(t, N) - Bcal(N, K, t) - (M * f(Fr(1), N) - Bcal(N, K, Fr(1)))


def main():
    points = [Fr(0)] + [Fr(1, j) for j in range(10, 0, -1)]
    left = [third_message_gain(t) for t in points]
    right = [interaction(t) for t in points]

    check(all(third_message_gain(t) == (min(Fr(1), 2 * (1 - t)) - (1 - t)) / 16 for t in points),
          "left panel: 2 Delta [min{d, h(1-t)} - d(1-t)] = (min{1, 2(1-t)} - (1-t))/16")
    grid = [Fr(i, 40) for i in range(41)]
    check(all(third_message_gain(t) == (t / 16 if t <= Fr(1, 2) else (1 - t) / 16) for t in grid),
          "left panel: t/16 on [0, 1/2] and (1-t)/16 on [1/2, 1] (41 points)")
    check(third_message_gain(Fr(1, 2)) == Fr(1, 32), "left panel: peak 1/32 at t = 1/2")
    table_k2 = {Fr(0): Fr(27, 16), Fr(1, 4): Fr(27, 16), Fr(1, 2): Fr(27, 16), Fr(3, 4): Fr(55, 32), Fr(1): Fr(7, 4)}
    table_k3 = {Fr(0): Fr(27, 16), Fr(1, 4): Fr(109, 64), Fr(1, 2): Fr(55, 32), Fr(3, 4): Fr(111, 64), Fr(1): Fr(7, 4)}
    check(all(third_message_gain(t) == table_k3[t] - table_k2[t] for t in table_k2),
          "left panel at t = 0, 1/4, 1/2, 3/4, 1 = column k = 3 minus column k = 2 of the table of Section 2.3")
    q = 1 - P
    check(interaction(Fr(1, 2)) == P * (5 * q ** 4 - 10 * q ** 9) == Fr(108945, 524288),
          "right panel: I(1/2) = p(5q^4 - 10q^9) = 108945/524288")
    check(interaction(Fr(0)) < 0 and interaction(Fr(1)) == 0, "right panel: I(0) = %s < 0, I(1) = 0" % interaction(Fr(0)))
    lin = True
    for fn in (third_message_gain, interaction):
        for x, y in zip(points, points[1:]):
            for i in range(8):
                s = x + (y - x) * Fr(i, 7)
                lin &= fn(s) == fn(x) + (fn(y) - fn(x)) * Fr(i, 7)
    check(lin, "both curves are linear between consecutive breakpoints (eight exact points per segment)")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["t", "third_message_gain_binary_example", "interaction_I_ten_buyers",
                     "third_message_gain_decimal", "interaction_I_decimal"])
        for t, g, i in zip(points, left, right):
            wr.writerow([str(t), str(g), str(i), "%.12f" % float(g), "%.12f" % float(i)])
    print("wrote data/frontiers.csv (%d rows)" % len(points))
    for t, g, i in zip(points, left, right):
        print("   t = %-5s  gain %-6s  I(t) = %s" % (t, g, i))

    plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    xs = [float(t) for t in points]
    for ax, ys, title in ((axes[0], left, "Gain from a third message"),
                          (axes[1], right, "Joint loss minus the single losses")):
        ax.axhline(0, color="0.6", lw=0.8)
        ax.plot(xs, [float(y) for y in ys], color="black", lw=1.6)
        ax.plot([0.5], [float(ys[points.index(Fr(1, 2))])], marker="o", ms=4, color="black")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
        ax.set_xlabel("Cap relative to the low value, t = b/a")
        ax.set_title(title, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks([0, 1 / 64, 1 / 32])
    axes[0].set_yticklabels(["0", "1/64", "1/32"])
    axes[0].set_ylim(-0.001, 0.035)
    axes[1].set_yticks([-0.3, -0.15, 0, 0.15, 0.3])
    axes[1].set_yticklabels(["\u22120.30", "\u22120.15", "0", "0.15", "0.30"])
    axes[1].set_ylim(-0.39, 0.34)
    fig.tight_layout(w_pad=2.0)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print("wrote paper/frontiers.pdf")
    print("RESULT: PASS" if not FAIL else "RESULT: FAIL (%d)" % len(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
