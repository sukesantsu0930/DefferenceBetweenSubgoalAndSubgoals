#!/usr/bin/env bash
set -euo pipefail

# Run ONLY Experiment B for h=2..9.
#
# Usage:
#   cd Predator_Prey
#   bash run_experiment_B_h2_9.sh
#
# Optional env vars:
#   DEVICE=cuda|cpu
#   JOBS=4
#   MAIN_TRAINING_ROOT=checkpoints/main_training
#   OPPONENT_SET_DIR=checkpoints/pretraining/fixed_opponents
#   OPPONENT_SET=test|training
#   NUM_SCENARIOS=50
#   ROLLOUT_DEPTH=5
#   NUM_ROLLOUTS=32
#   K_GOAL_MAX=5
#   SCENARIO_SEED=0
#   ENV_SEED_BASE=0
#   SELF_SEED_BASE=0
#   OUT_DIR=experiments_outputs/expB_h2_9_<timestamp>
#
# Output:
#   <OUT_DIR>/episodes.csv, summary.json, to_visualize.json
#   plus per-h folders for visualization convenience:
#     <OUT_DIR>/B_h2, B_h3, ..., B_h9

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DEVICE="${DEVICE:-cuda}"
JOBS="${JOBS:-4}"
MAIN_TRAINING_ROOT="${MAIN_TRAINING_ROOT:-checkpoints/main_training}"
OPPONENT_SET_DIR="${OPPONENT_SET_DIR:-checkpoints/pretraining/fixed_opponents}"
OPPONENT_SET="${OPPONENT_SET:-test}"

NUM_SCENARIOS="${NUM_SCENARIOS:-1000}"
ROLLOUT_DEPTH="${ROLLOUT_DEPTH:-5}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-32}"
K_GOAL_MAX="${K_GOAL_MAX:-5}"

SCENARIO_SEED="${SCENARIO_SEED:-0}"
ENV_SEED_BASE="${ENV_SEED_BASE:-0}"
SELF_SEED_BASE="${SELF_SEED_BASE:-0}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-experiments_outputs/expB_h2_9_${STAMP}}"
mkdir -p "$OUT_DIR"

if [[ ! -d "$MAIN_TRAINING_ROOT" ]]; then
  echo "ERROR: MAIN_TRAINING_ROOT not found: $MAIN_TRAINING_ROOT" >&2
  exit 1
fi
if [[ ! -d "$OPPONENT_SET_DIR" ]]; then
  echo "ERROR: OPPONENT_SET_DIR not found: $OPPONENT_SET_DIR" >&2
  exit 1
fi

echo "[expB_h2_9] out_dir=$OUT_DIR"
echo "[expB_h2_9] device=$DEVICE opponent_set=$OPPONENT_SET"
echo "[expB_h2_9] jobs=$JOBS"
echo "[expB_h2_9] main_training_root=$MAIN_TRAINING_ROOT"
echo "[expB_h2_9] opponent_set_dir=$OPPONENT_SET_DIR"
echo "[expB_h2_9] num_scenarios=$NUM_SCENARIOS rollout_depth=$ROLLOUT_DEPTH num_rollouts=$NUM_ROLLOUTS K_goal_max=$K_GOAL_MAX"

python3 experiments/run_experiments.py B \
  --main_training_root "$MAIN_TRAINING_ROOT" \
  --opponent_set_dir "$OPPONENT_SET_DIR" \
  --opponent_set "$OPPONENT_SET" \
  --num_scenarios "$NUM_SCENARIOS" \
  --scenario_seed "$SCENARIO_SEED" \
  --env_seed_base "$ENV_SEED_BASE" \
  --self_seed_base "$SELF_SEED_BASE" \
  --rollout_depth "$ROLLOUT_DEPTH" \
  --num_rollouts "$NUM_ROLLOUTS" \
  --K_goal_max "$K_GOAL_MAX" \
  --h_values 2 3 4 5 6 7 8 9 \
  --jobs "$JOBS" \
  --device "$DEVICE" \
  --output_dir "$OUT_DIR"

echo "[expB_h2_9] DONE: $OUT_DIR"


