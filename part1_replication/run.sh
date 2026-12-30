#!/usr/bin/env bash
# Train and evaluate the five runs used in the results. One GPU with about 46 GB; roughly 10 hours per run on an L40S.
#   bash part1_replication/run.sh            # everything
#   bash part1_replication/run.sh real-s0    # one run
# TRAIN_PY and EVAL_PY can point to two environments (requirements-train.txt, requirements-eval.txt).
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_PY=${TRAIN_PY:-python}; EVAL_PY=${EVAL_PY:-python}
HELDOUT=${DATA_DIR:-$PWD/data}/velocity_heldout/heldout.jsonl
RUNS=${RUNS_DIR:-$PWD/runs}; mkdir -p logs "$RUNS"
VF="velocity&frequency"

evaluate() {  # $1 = short name, $2 = model folder or id
  for SEED in 0 1 2; do
    "$EVAL_PY" shared/tomato_eval.py --model "$2" --name "$1_tomato_seed$SEED" --mode think --seed "$SEED"
    "$EVAL_PY" shared/tomato_eval.py --model "$2" --name "$1_synthetic_seed$SEED" --mode think --seed "$SEED" --items "$HELDOUT"
  done
  for ORDER in orig reverse; do
    "$EVAL_PY" shared/tomato_eval.py --model "$2" --name "$1_tomato_$ORDER" --mode letters --frame-order "$ORDER" --dims "$VF"
    "$EVAL_PY" shared/tomato_eval.py --model "$2" --name "$1_synthetic_$ORDER" --mode letters --frame-order "$ORDER" --items "$HELDOUT"
  done
}

train() {  # $1 = run name, then the arguments of train_grpo.py
  local NAME=$1; shift
  [ -d "$RUNS/$NAME/final" ] || "$TRAIN_PY" part1_replication/train/train_grpo.py --out "$NAME" "$@" 2>&1 | tee "logs/train_$NAME.log"
  [ -d "$RUNS/$NAME/merged" ] || "$TRAIN_PY" part1_replication/train/merge_adapter.py "$NAME"
}

for M in ${@:-base real-s0 real-s1 real-s2 shuffled-a shuffled-b}; do
  case $M in
    base)       evaluate base "${BASE_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"; continue ;;
    real-s?)    NAME=real_labels-${M#real-};       train "$NAME" --condition real_labels --seed "${M#real-s}" ;;
    # Seeds 0 and 1 of permutation 0 collapsed onto one letter, so shuffled-a is training seed 2 (see LIMITS.md).
    shuffled-a) NAME=shuffled_labels-perm0-s2;     train "$NAME" --condition shuffled_labels --permutation 0 --seed 2 ;;
    shuffled-b) NAME=shuffled_labels-perm1-s0;     train "$NAME" --condition shuffled_labels --permutation 1 --seed 0 ;;
    *) echo "unknown run $M"; exit 1 ;;
  esac
  case $M in shuffled-*) "$TRAIN_PY" part1_replication/train/check_run.py "$NAME" ;; esac
  evaluate "$M" "$RUNS/$NAME/merged"
done
"$EVAL_PY" part1_replication/analyze/collect_items.py
echo "Done. Rebuild the tables with: bash make_tables.sh"
