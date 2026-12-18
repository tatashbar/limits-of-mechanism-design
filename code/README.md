# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Section, statement, equation and figure numbers are those of the paper. Packages: see `requirements.txt` (numpy and scipy, whose HiGHS solver proposes the solutions of the linear programs; sympy for exact algebra with square roots, logarithms and symbolic identities; matplotlib for the figures); everything else is the Python 3 standard library. Random instances use fixed seeds. Run times were measured on a laptop. `bash replay.sh` runs all of them (about 10 minutes).

The programs check computed statements and test the theorems on examples; the proofs are in the paper. "Exact" means rational arithmetic (Python fractions and integers) or exact algebraic numbers; "floating point" means double precision. A "certified" linear program is one whose optimum is accepted only with a rational primal point and a rational dual point that satisfy all constraints exactly and have equal values (`common/certified_lp.py`); the floating-point solver only proposes them. Four printed results rest on exact computations: the table of Section 2.3 (`binary/certificate_table.py`; its entries also follow from Theorem 2.2), the grid value of Section 7.4 (`program/grid_certificates.py`), and the Bernstein minima and the decimal bounds of Theorem 7.4 (`program/five_messages.py`); so are the values G(0.9, k) of Section 8.1 (`outside/scarce_low_type.py`).

The figure programs also write the data tables of the two figures to `data/frontiers.csv` and `data/ranking_gain.csv` (exact values and decimals).

## figures

Figures and their data tables.

- `figures/frontiers.py`: Draws Figure 1 (Section 3.2) into `paper/frontiers.pdf` and writes `data/frontiers.csv`: left, the gain of a third message over two in the binary example of Section 2.3 (a = 1/2, raw surplus), t/16 up to t = 1/2 and (1 - t)/16 after, equal at five caps to the difference of two columns of the table of Section 2.3; right, the interaction term (6) for ten buyers, with I(1/2) = 108945/524288; both linear between the breakpoints 1/j, checked exactly. Needs matplotlib. About 5 seconds.
- `figures/ranking_gain.py`: Draws Figure 2 (Section 6.3) into `paper/ranking_gain.pdf` and writes `data/ranking_gain.csv`: the value of the fourth message Gamma(b) of Corollary 6.3 in the two-good example as a function of the static cap, from its closed pieces (zero up to 1/2, linear on [1/2, 1] and on [1, sqrt(99)/4], quadratic up to 5/2, the plateau 1/512 after), checked exactly against the general formula of the corollary; the values 0.7832, 1.9482 and 1.953125 thousandths. Needs sympy and matplotlib. About 20 seconds.

## common

Shared modules (each tests itself when run alone).

- `common/certified_lp.py`: The exact certificate of a linear program used by the other programs: rational primal and dual points with equal values, checked in integer arithmetic, with x >= 0 and y >= 0 (rounding of the floating solution, or exact recovery of the vertex from its supports); run alone it solves four small programs with known optima and rejects wrong certificates, including a primal point with a negative coordinate. Needs numpy and scipy. About 5 seconds.
- `common/implementation_lp.py`: The linear program of Theorem 1.1 for fixed reporting partitions (supply, cap, participation, every deviation against every opposing message, optional credibility rows of Theorem 4.1), and the certified optimum over all partition tuples; run alone it solves a one-buyer example by hand-checked numbers. Needs numpy and scipy. About 5 seconds.

## model

The finite implementation test (Section 1).

- `model/eliminating_prices.py`: The paragraph "Eliminating prices": on 4,000 random instances prices exist exactly when the difference-constraint graph has no negative cycle (shortest-path prices or the cycle verified exactly); a floating-point feasibility test agrees. Needs numpy and scipy. About 30 seconds.

## binary

Binary values without a retention premium (Section 2).

- `binary/efficiency_threshold.py`: Theorem 2.1 (Section 2.1): the message threshold 2^ceil(D) by brute force over partition profiles; the cap threshold a D as the exact optimum of certified linear programs (six (n, m), two values of a) and a ceil(D) for deterministic allocations with one good (n = 2, 3); the random-priority construction (dominance, participation, efficiency, largest mean charge a D, ceil(D) bits) for eight (n, m), exact. Needs numpy and scipy. About 10 seconds.
- `binary/frontier.py`: Theorem 2.2 (Section 2.2): for six symmetric priors (four with full support, two with zero masses), four caps (two for a = 0) and k = 1 to 4, the certified optimum over all 225 pairs of partitions equals first best minus the loss formula (4,950 certified programs); the three attaining rules and their mixtures checked exactly; the remarks after the theorem on random parameters. Exact. Needs numpy and scipy. About a minute and a half.
- `binary/certificate_table.py`: The table of Section 2.3: all 225 pairs of partitions at the nine settings (a = 1/2 with five caps, a = 0 with four), 2,025 certified linear programs; the 20 printed values and the jump from 1 to 3/2 at a = 0, each equal to the formula of Theorem 2.2; the counts 1, 7, 6, 1 and 1, 64, 196, 225. Exact. Needs numpy and scipy. About 30 seconds.

## targets

The target model: joint frontier and enforcement (Sections 3 and 4).

- `targets/joint_frontier.py`: Theorem 3.1 against the certified optimum over all partition profiles on five instances (two at the boundary of (2)), five caps, k up to m + 2; Section 3.2 (I(1/2) = 108945/524288, linearity between breakpoints, loss regions on 300 random parameter sets); Section 3.3 (the mass condition is needed: gain 46/25 at b = 0 where Theorem 3.1 would give 0; the pooled rule with r/d = 1/10 beats Theorem 3.1 exactly from three buyers per item; the exact alternative equals the certified optimum on six instances). Exact. Needs numpy and scipy. About 50 seconds.
- `targets/enforcement.py`: Theorem 4.1: the example values 1/2, 29/48, 11/12 by the formula and by the certified optimum with the credibility rows; the enforceable frontier and the least penalty (c t - b)_+ on two parameter sets (78 cases); the post-draw charge scheme on 3,000 random cases. Exact. Needs numpy and scipy. About 10 seconds.

## continuous

Dependence and continuous values (Section 5).

- `continuous/correlated_participation.py`: Section 5.1: an exchangeable mixture prior meeting the conditional mass condition; the certified optimum over all partition pairs equals d B_n(K, t) with the exchangeable f, also with pre-draw rescission; first best m d f_1(n). Exact. Needs numpy and scipy. About 5 seconds.
- `continuous/low_cube_and_ordered.py`: Section 5.2: the radial inequality of Lemma 5.1 (exact on 1,500 rational points, Monte Carlo for the average in floating point); increments, concavity and balancing of f_t; the cyclic blocks; the summation by parts of Theorem 5.2; the bookkeeping of Theorem 5.3, its first-best formula and the hypotheses of the example. Exact except the Monte Carlo average. Theorems 5.2 and 5.3 concern continuous types and are tested in their finite steps. Needs numpy and sympy. About 20 seconds.
- `continuous/two_buyer_ranking.py`: Theorem 5.4 (increments of H, the triangle loss, the interleaved rule losing exactly w/(6(s-1)^2) for s = 2 to 11, random interval reports, dominance of the large-cap prices, balancing), the remark p^2 w/4, and the construction of Proposition 5.5 on four instances. Exact and symbolic. Needs sympy. About 5 seconds.

## ranking

The value of ranking at intermediate caps (Section 6).

- `ranking/first_extra_message.py`: Lemma 6.2 and the inequalities of the proof of Theorem 6.1 on random exact cases; Corollary 6.3 (A(s), s_0, the cutoff s_* against a floating-point grid, C = aR); the closed formula for a/2 < b <= a stated in the introduction (symbolic); the numerical instance (23/128, (10 - 3 sqrt 11)/128, the shares and charges, the plateau 1/512). Exact and symbolic except where said. Needs numpy and sympy. About 20 seconds.

## program

Arbitrary finite alphabets (Section 7).

- `program/comparison_program.py`: The scalar comparison program (10) at fixed cuts in floating point: Corollary 6.3 against the program at 14 caps and the values of Figure 2; Theorem 5.4 at a large cap; the scaling of Theorem 7.3 at 30 cut pairs and four caps; S_22 = J_* at the cuts of Theorem 7.4 and a random search below the bounds of its proof; the rounding bound of Section 7.4 on 300 cut pairs. Floating point. Needs numpy and scipy. About a minute and a half.
- `program/maximal_tables.py`: Lemma 7.2 on 2,250 random maximal tables with H/B <= 2 (and, for information, 750 tables outside the hypothesis). Floating point. Needs numpy and scipy. About 20 seconds.
- `program/grid_certificates.py`: Section 7.4, "A second numerical test": the 4,096 grid programs (cuts on multiples of 1/8, at most four intervals per buyer) each certified exactly, the 225 count profiles, the grid value 98297/545792 with two intervals for each buyer on each item and cuts 3/8 and 5/8, and the rounding upper bound 101495/545792. Exact. Needs numpy, scipy and sympy. About a minute and a half.
- `program/five_messages.py`: Theorem 7.4: every symbolic step (J(q, r), the substitution, J_*, its derivative and the quartic); rational bisection with an exact error bound giving q = 0.42479216, r = 0.70445548 and 0.180104100312853149 < G(3/4, 5) < 0.180104100312853150; the constants I < 101/1000 and 6099/57200; the Bernstein certificate, all 23,116 coefficients in exact arithmetic with minima 1/80, 1089/3200 and 71671/1638400. Exact and symbolic. Needs sympy. About 20 seconds.

## outside

A scarce low type and correlated information (Section 8).

- `outside/scarce_low_type.py`: Proposition 8.1: every number of the example; the relaxed bound of the proof by brute force over partition pairs and triples (ten parameter sets); the certified optimum over all 225 partition pairs of the example at b = 1 (equal to the proposition) and at b = 9/10 (exact values 0, 29/50, 689/500, 151/100). Exact. Needs numpy and scipy. About 30 seconds.
- `outside/full_reporting.py`: Theorem 8.2: the certified optimum of the direct program equals that of the program of the theorem on 73 random correlated laws ((n, m) = (2,2), (2,3), (3,3)); the scalar formula for two independent buyers on 33 instances; outside the theorem, n = 3 > m = 2: the program is still an upper bound, and on ten random laws it is not attained for some of them. Exact. Needs numpy and scipy. About 10 seconds.

## algebra

A finite exact method and a correlated example (Section 9).

- `algebra/transcendental_example.py`: Proposition 9.2: the density, the conditional mean, the key inequality on 20,000 exact random instances, the value log(2)/24 - 1/48, the radial step under adversarial selection; a Monte Carlo cross-check in floating point. Needs sympy. About 10 seconds.

## computation

Algorithms (Section 10).

- `computation/finite_inputs.py`: The paragraph "Finite inputs": the number of partition tuples by Stirling numbers against enumeration, and the numbers of variables and rows of each linear program counted on the programs themselves (with and without rescission). Exact. Needs numpy and scipy (to load the program builder). About 5 seconds.

## revenue

The separate revenue example (Appendix A).

- `revenue/revenue_example.py`: Appendix A: the survival function and virtual values, E[phi] = 3/2, R_d for unit demand (d = 1 to 5), the certificate integral and R_2 = 4/9 + 2 sqrt 2/27 for two additive goods, the two revenues at m = 2 (107/32 + sqrt 2/24 and 3 + 3/32 + sqrt 3/8), 27/8 for separate sale, the revenue of the construction; a menu grid and a Monte Carlo simulation in floating point. Needs sympy. About 10 seconds.
