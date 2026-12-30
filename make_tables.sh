#!/usr/bin/env bash
# Rebuild every results table and figure from the saved scores. No GPU, a few seconds. Needs numpy and matplotlib.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}; P=part2_where_training_acts
{
  $PY part1_replication/analyze/accuracy.py
  $PY part1_replication/analyze/reversal_paired.py
  $PY $P/check_forward.py check
  $PY $P/frame_order.py
  $PY $P/layer_bands.py report
  for T in synthetic tomato; do
    $PY $P/patch_within_model.py report --target $T
    for M in real-s0 real-s1 real-s2; do $PY $P/patch_between_models.py report --target $T --tuned $M; done
  done
} > /dev/null
$PY figures/make_figures.py
echo "Tables: results/part1/*.md, results/part2/*.md"
