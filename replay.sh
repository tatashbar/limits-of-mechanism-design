#!/usr/bin/env bash
# Run every program from the repository root and compare its last line with RESULT: PASS.
# The figure programs rewrite paper/*.pdf and data/*.csv (byte-identical on every run).
cd "$(dirname "$0")" || exit 1
status=0
for f in \
    code/figures/frontiers.py \
    code/figures/ranking_gain.py \
    code/common/certified_lp.py \
    code/common/implementation_lp.py \
    code/model/eliminating_prices.py \
    code/binary/efficiency_threshold.py \
    code/binary/frontier.py \
    code/binary/certificate_table.py \
    code/targets/joint_frontier.py \
    code/targets/enforcement.py \
    code/continuous/correlated_participation.py \
    code/continuous/low_cube_and_ordered.py \
    code/continuous/two_buyer_ranking.py \
    code/ranking/first_extra_message.py \
    code/program/comparison_program.py \
    code/program/maximal_tables.py \
    code/program/grid_certificates.py \
    code/program/five_messages.py \
    code/outside/scarce_low_type.py \
    code/outside/full_reporting.py \
    code/algebra/transcendental_example.py \
    code/computation/finite_inputs.py \
    code/revenue/revenue_example.py; do
    last=$(python3 -I -B "$f" | tail -1 | tr -d '\r')
    echo "$f: $last"
    [ "$last" = "RESULT: PASS" ] || status=1
done
exit $status
