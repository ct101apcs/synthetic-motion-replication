#!/usr/bin/env bash
# All GPU steps of part 2, in order. Needs the adapters and merged models of part 1. Every step can be stopped and restarted.
#   bash part2_where_training_acts/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${TRAIN_PY:-python}; P=part2_where_training_acts

$PY $P/check_forward.py score
$PY $P/check_forward.py check

# Which layers' weights matter: all groups on one seed, the decisive ones on the other two
$PY $P/layer_bands.py run --adapter real-s0
for M in real-s1 real-s2; do
  $PY $P/layer_bands.py run --adapter $M --configs full,L0-13,L14-27,L7-13,full-L7-13
done
# Follow-up inside layers 0-13, chosen after seeing the results above
$PY $P/layer_bands.py run --adapter real-s0 --configs fine
for M in real-s1 real-s2; do
  $PY $P/layer_bands.py run --adapter $M --configs L11,L10-13,L4-13,L7-13:attn,L7-13:mlp,L7-13:qk,L7-13:vo,full-L10-13,full-L7-9
done

# Where the order signal is carried inside one model
for M in base real-s0; do
  $PY $P/patch_within_model.py run --model $M
  $PY $P/patch_within_model.py run --model $M --layers 4,8,12,13,14,15,16,17 --tag fine \
    --groups patch0,patch1,patch2,patch3,patch4,patch5,patch6,patch7,question,options
  $PY $P/patch_within_model.py run --model $M --layers 13,15,17,19,21 --tag odd
  $PY $P/patch_within_model.py run --model $M --target tomato --layers 4,8,12,14,15,16,22 --groups video,patch0,patch7,question+options,options,final
done
$PY $P/patch_within_model.py run --model shuffled-b --layers 4,8,12,14,16,18,20,22 --groups video,markers,timestamps,question+options,final

# Where the gain appears across models: a full sweep on synthetic clips, then fixed sites on every seed and on TOMATO
for PAIR in tuned_into_base base_into_tuned shuffled_into_base; do $PY $P/patch_between_models.py run --pair $PAIR; done
SITES=14@all,14@video+markers+timestamps,14@question+options,15@options,16@question+options,22@final,24@final
for T in synthetic tomato; do
  for M in real-s0 real-s1 real-s2; do
    for PAIR in tuned_into_base base_into_tuned; do
      $PY $P/patch_between_models.py run --pair $PAIR --tuned $M --target $T --sites $SITES --tag sites
    done
  done
  $PY $P/patch_between_models.py run --pair shuffled_into_base --target $T --sites $SITES --tag sites
done
