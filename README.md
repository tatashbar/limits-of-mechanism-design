# The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper VII. The series has eleven papers, all work in progress; for the most recent version of each, check its GitHub repository:

- Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform), DOI 10.5281/zenodo.25374272
- Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations), DOI 10.5281/zenodo.25374124
- Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals), DOI 10.5281/zenodo.25372833
- Paper IV: [The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds](https://github.com/tatashbar/limits-of-economic-aggregation), DOI 10.5281/zenodo.25400047
- Paper V: [The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection](https://github.com/tatashbar/predictive-limits-of-nash-equilibrium), DOI 10.5281/zenodo.25400049
- Paper VI: [The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays](https://github.com/tatashbar/limits-of-market-stability), DOI 10.5281/zenodo.25400051
- Paper VII (this repository): [The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions](https://github.com/tatashbar/limits-of-mechanism-design), DOI 10.5281/zenodo.25400054
- Paper VIII: [The Limits of AI and the Value of Human Judgment in Economic Policy](https://github.com/tatashbar/limits-of-ai-and-the-value-of-human-judgment), DOI 10.5281/zenodo.25435012
- Paper IX: [The Unobservable Foundations and Limits of Macroeconomic Policy: Joint Identification of Natural Interest Rates, Potential Output, Fiscal Capacity, and Optimal Stabilization](https://github.com/tatashbar/unobservable-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574584
- Paper X: [The Distributional Foundations and Limits of Macroeconomic Policy: Household Heterogeneity, Wealth–Earnings Dependence, and Optimal Monetary and Fiscal Policy](https://github.com/tatashbar/distributional-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574816
- Paper XI: [The Limits of Monetary Diagnosis: When the Gaps Are Unknown but the Policy Is Clear. Natural Interest Rates, Potential Output, and Fiscal Capacity under Debt-Service Feedback](https://github.com/tatashbar/limits-of-monetary-diagnosis), DOI 10.5281/zenodo.25577768

Tohid Atashbar. Version 1.2, 23 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25400054 (all versions). Version 1.2: https://doi.org/10.5281/zenodo.25580094

## What this is

A paper (`paper/limits_of_mechanism_design.pdf`, with its LaTeX source `paper/limits_of_mechanism_design.tex`, one file with the reference list inside, and the two figures `paper/frontiers.pdf` and `paper/ranking_gain.pdf` that it includes), twenty-one programs and two shared modules that recompute the numbers of the paper and test its theorems on examples (in `code/`; two of the programs draw the figures), their saved outputs (`code/outputs/`), and the data tables of the two figures (`data/frontiers.csv`, `data/ranking_gain.csv`), written by the figure programs. `CHANGES.md` records the versions.

## Changes in version 1.2

The series footnote and the series paragraph list Papers IX, X and XI.

Version 1.1 remains available under the DOI https://doi.org/10.5281/zenodo.25435534.

## Changes in version 1.1

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed.

Version 1.0 remains available under the DOI https://doi.org/10.5281/zenodo.25400055.

## The question

A seller of several indivisible goods wants to maximize total surplus. Each buyer can send only one of k messages, and no realized payment may exceed a common cap b. Both limits are familiar on their own: few bids per bidder, and budgets that rule out the prices an efficient auction would charge. The paper asks what the two limits cost together, and how much one more message buys when the cap binds. Messages are sent once and simultaneously; dominance and participation are required against every opposing message profile, in expectation over the mechanism's lottery; payments lie in [0, b] in every draw, so a buyer may pay in a draw in which it receives nothing.

## Results and their status

Statement numbers are those of the paper (statements are numbered within sections).

1. **Theorem 1.1 (finite implementation test).** With finite type sets, an outcome is implementable with pure reporting strategies if and only if it factors through one partition of each buyer's types into at most k cells and satisfies linear incentive, participation, supply and cap constraints; restricting to pure reporting does not lower the optimal surplus. *Proved; it applies the tools of Rochet (1987), Mualem (2014) and Conitzer and Sandholm (2002); the price test after it was checked exactly on random instances.*
2. **Theorem 2.1 (binary efficiency threshold).** With n buyers, m goods, values in {a, 1} with a < 1, no retention value and a full-support prior, full efficiency with lotteries is possible exactly when k >= 2^ceil(m(n-1)/n) and b >= a m(n-1)/n; deterministic allocations need b >= a ceil(m(n-1)/n). *Proved; checked exactly for small numbers of buyers and goods.*
3. **Theorem 2.2 (exact frontier for two buyers and two goods)** in the cap and the number of messages. *Proved; checked against the certified optimum over all pairs of reporting partitions in 4,950 exact linear programs. The table of Section 2.3 follows from it and was also computed exactly (2,025 certified programs).*
4. **Theorem 3.1 (sharp joint frontier).** When each buyer has at most one target good and the two inequalities (2) hold, the exact gain at every cap and message limit is d B_n(K, t): single-good requests spread evenly across goods, each served by lottery up to the share the cap allows. Section 3.3 shows that each inequality is needed. *Proved; checked exactly on five instances.*
5. **Theorem 4.1 (minimum enforcement).** In the target model under (2), if the seller can cancel whole contracts before the lottery is drawn, the least penalty per cancelled contract that keeps the static optimum is (ct - b)_+ for k >= 2. *Proved; checked exactly. The post-draw result holds for single-price menus only.*
6. **Lemma 5.1, Theorems 5.2 and 5.3 (continuous values).** With a low type uniform on the whole cube [0, a]^m and the mass condition (7), the frontier extends to ordered premia and to identically distributed buyers with nearly constant premia, for k <= m + 1. *Proved; their finite steps checked.*
7. **Theorem 5.4 and Proposition 5.5 (ranking messages).** For two buyers with uniform premia and large caps every alphabet is solved good by good (on each good the interleaved rule of Blumrosen, Nisan and Segal 2007); with a nonconstant premium, the step from m + 1 to m + 2 messages raises the optimum if and only if the share z that the cap allows exceeds 1/n. *Proved; checked exactly and symbolically.*
8. **Theorem 6.1, Lemma 6.2 and Corollary 6.3 (the first extra message).** Under the assumptions of Theorem 5.3 with an atomless premium, for m >= n the first additional message per buyer is priced exactly at every cap (with h messages per buyer the formula is exact when nh <= m and an upper bound otherwise); for two buyers with uniform premia, under the mass condition (7) and u >= p(u + w/2), with static commitment and a/2 < b <= a, its value is p^2 w (2b - a)/(sqrt(c+u) + sqrt(c+u+w))^2. *Proved; checked exactly and symbolically, and against the scalar program in floating point.*
9. **Theorem 7.1, Lemma 7.2 and Theorem 7.3 (every finite alphabet).** For two buyers with uniform premia, u >= p(u + w), the mass condition (7) and independent uniform values on the other goods, every finite alphabet reduces to scalar comparison programs and a two-budget dynamic program; for a/2 <= b <= a and k >= m + 1 one choice of intervals is optimal for all such caps. *Proved; tested in floating point only.*
10. **Theorem 7.4 (five messages).** A five-message example is solved through a quartic equation; at b = 3/4 the gain lies between 0.180104100312853149 and 0.180104100312853150. *Computer-assisted: three rational Bernstein minima and a rational bisection, computed in exact arithmetic. The grid value 98297/545792 of Section 7.4 is computed exactly (4,096 certified programs); it is the optimum over cuts on a grid of eighths and so a lower bound.*
11. **Proposition 8.1 and Theorem 8.2.** When the low type is scarce, the marginal value of a message can rise before it falls; with arbitrarily correlated finite types, m >= n and k >= m + 1, the optimum is a linear program. *Proved; checked exactly; the values G(0.9, k) of Section 8.1 are computed exactly and not derived in the text.*
12. **Theorem 9.1 and Proposition 9.2.** For piecewise polynomial densities of independent buyers, or a joint density affine in each buyer's vector, the exact optimum is algebraic and computable by real quantifier elimination, with no bound on the running time; a rational polynomial density can give a transcendental optimal gain, and an adversarial choice among dominant strategies can remove the whole gain. *Proved; Theorem 9.1 is not implemented by any program; Proposition 9.2 checked.*
13. **Appendix A.** A separate revenue example, with specialists and one flexible buyer, that has neither caps nor message limits. *Proved; the revenue identity checked at m = 2 only.*

## What is known and is used as such

The cycle conditions for quasi-linear implementation (Rochet 1987) and their form with publicly known budgets (Mualem 2014); randomized dominant-strategy design on finite type sets as a linear program (Conitzer and Sandholm 2002); for one good and two bidders, priority rules with threshold strategies and the loss of the interleaved rule for uniform values (Blumrosen, Nisan and Segal 2007); charges of the all-pay kind and lotteries in auctions with budget-constrained buyers (Laffont and Robert 1996; Maskin 2000; Pai and Vohra 2014; Che, Gale and Kim 2013); priority pricing (Wilson 1989); real quantifier elimination (Basu 2014); the Hermite-Lindemann theorem; the classical single-buyer inputs of Appendix A (Manelli and Vincent 2006; Pavlov 2011; Haghpanah and Hartline 2015). Okada and Mikami (2026) gave an explicit optimal auction for a symmetric instance of the revenue question of Appendix A before it. Section 11 of the paper gives all comparisons.

## Limits

Every result is for the stated model: messages sent once and simultaneously, the specified weakly dominant strategies with their tie choices, and dominance and participation in expectation over the lottery; requiring participation in every draw can change the results. The exact frontiers hold on narrow domains: binary values with full support, or two buyers and two goods with two symmetries; one target good per buyer under (2); for continuous values a low type uniform on the whole cube, independent buyers, the mass condition (7) and, from Theorem 5.3 on, nearly constant premia; Sections 5.3, 6.3 and 7 are for two buyers with uniform premia. Closed forms exist only for the first extra message and for one five-message example. Theorem 9.1 is an existence and decidability result, with no running-time bound and no implementation.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (numpy, scipy, sympy, matplotlib):

    python3 -I -B code/binary/certificate_table.py

Each program prints what it checks and ends with `RESULT: PASS`; `bash replay.sh` runs all twenty-three files (about eleven minutes in all) and `code/README.md` describes each one and its run time. The saved outputs are in `code/outputs/`. The two figure programs rewrite `paper/frontiers.pdf`, `paper/ranking_gain.pdf` and the tables in `data/` with identical bytes. Every linear-programming optimum that the paper states as a value is certified: HiGHS, in floating point, only proposes the solutions, and an optimum is accepted only with nonnegative rational primal and dual solutions that satisfy every constraint exactly and have equal values. The tests of Sections 7.1 to 7.3 (`code/program/comparison_program.py`, `code/program/maximal_tables.py`) and a cross-check in `code/model/eliminating_prices.py` solve linear programs in floating point. `bash build.sh` typesets the paper in a new folder. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the printed numbers, in exact arithmetic where possible, and compared the cited results with their sources, and led to corrections (Theorem 1.1 is stated for pure reporting strategies, with the remark that this does not lower the optimal surplus; the hypotheses of the closed formula in the introduction and of Lemma 5.1 were made explicit; Theorem 5.4 was restated in two parts with the exact conditions on the cap; the two results of Section 2 became numbered theorems; the text now says that Theorem 6.1 gives only an upper bound when nh > m; the grid value of Section 7.4, the values of Section 8.1 and the remark after Theorem 8.2 are stated as what was computed; the description of the computations was replaced by what the programs of the repository check, and counts that no program of ours produces were dropped; a step in the proof of Theorem 6.1 and several other arguments were written out in full; and credits to earlier work were added). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions.* Version 1.2, 23 December 2026. https://doi.org/10.5281/zenodo.25400054 (all versions); https://github.com/tatashbar/limits-of-mechanism-design. See `CITATION.cff`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
