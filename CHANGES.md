# Changes

Version 1.2 (23 December 2026): the series footnote and the series paragraph list Papers IX, X and XI.

## Version 1.1 (19 December 2026)

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed.

## Version 1.0 (18 December 2026)

First public version of "The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions", Paper VII of the research series "The Limits of Economic Policy". Not yet peer reviewed.

- **Text.** Sections 1 to 11, Appendix A and Section 12 ("How this work was carried out", with the status of every result, a table of main results and open questions, the limits, the programs, earlier work and the series). Statements are numbered within sections: Theorem 1.1; Theorems 2.1 and 2.2; Theorem 3.1; Theorem 4.1; Lemma 5.1, Theorems 5.2, 5.3 and 5.4, Proposition 5.5; Theorem 6.1, Lemma 6.2, Corollary 6.3; Theorem 7.1, Lemma 7.2, Theorems 7.3 and 7.4; Proposition 8.1, Theorem 8.2; Theorem 9.1, Proposition 9.2 (21 statements). Equations (1) to (11), Figures 1 and 2, Table 1.
- **Checks made before the release** (described in Section 12 of the paper). Separate readings re-derived every proof, recomputed the printed numbers and compared the cited works with their sources. As a result: Theorem 1.1 is stated for pure reporting strategies, with the remark that this does not lower the optimal surplus; the hypotheses of the closed formula in the introduction and of Lemma 5.1 are stated in full; Theorem 5.4 is stated in two parts with the exact conditions on the cap; the two results of Section 2 are numbered Theorems 2.1 and 2.2; the text says that Theorem 6.1 gives only an upper bound when nh > m; the grid value of Section 7.4 is stated as an exact grid optimum and a lower bound, the values G(0.9, k) of Section 8.1 as exact computed values, and the remark after Theorem 8.2 as an exact computation that finds laws with n = 3, m = 2 for which its program is not attained; counts that no program of the repository produces were dropped; several arguments were written out in full; and credits to earlier work were added.
- **Programs.** Twenty-one programs and two shared modules in `code/`, with saved outputs in `code/outputs/`; every linear-programming optimum that the paper states as a value is certified by nonnegative rational primal and dual solutions that satisfy every constraint exactly and have equal values (the tests of Sections 7.1 to 7.3 are in floating point). The figures are drawn from their formulas by `code/figures/frontiers.py` and `code/figures/ranking_gain.py`, which also write the tables in `data/`.
