#!/usr/bin/env bash
set -euo pipefail

# Run ONLY Experiment A for h in {2..9}.
#
# Usage:
#   cd Predator_Prey
#   bash run_experiment_A_h2_9.sh
#
# Optional env vars:
#   DEVICE=cuda|cpu
#   JOBS=4
#   CKPT_BASE=checkpoints/main_training/base_shared_50k/ep45000/models.pt
#   OPPONENT_SET_DIR=checkpoints/pretraining/fixed_opponents
#   OPPONENT_SET=test|training
#   NUM_SCENARIOS=50
#   ROLLOUT_DEPTH=5
#   NUM_ROLLOUTS=32
#   K_GOAL_MAX=5
#   SCENARIO_SEED=0
#   ENV_SEED_BASE=0
#   SELF_SEED_BASE=0
#   OUT_ROOT=experiments_outputs/expA_h2_9_<timestamp>
#
# Output:
#   <OUT_ROOT>/A_h2, A_h3, ..., A_h9

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DEVICE="${DEVICE:-cuda}"
JOBS="${JOBS:-4}"
CKPT_BASE="${CKPT_BASE:-checkpoints/main_training/base_shared_50k/ep45000/models.pt}"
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
OUT_ROOT="${OUT_ROOT:-experiments_outputs/expA_h2_9_${STAMP}}"
mkdir -p "$OUT_ROOT"

if [[ ! -f "$CKPT_BASE" ]]; then
  echo "ERROR: CKPT_BASE not found: $CKPT_BASE" >&2
  exit 1
fi
if [[ ! -d "$OPPONENT_SET_DIR" ]]; then
  echo "ERROR: OPPONENT_SET_DIR not found: $OPPONENT_SET_DIR" >&2
  exit 1
fi

echo "[expA_h2_9] out_root=$OUT_ROOT"
echo "[expA_h2_9] device=$DEVICE jobs=$JOBS opponent_set=$OPPONENT_SET"
echo "[expA_h2_9] ckpt_base=$CKPT_BASE"
echo "[expA_h2_9] opponent_set_dir=$OPPONENT_SET_DIR"
echo "[expA_h2_9] num_scenarios=$NUM_SCENARIOS rollout_depth=$ROLLOUT_DEPTH num_rollouts=$NUM_ROLLOUTS K_goal_max=$K_GOAL_MAX"

run_A_one() {
  local h="$1"
  echo "[expA_h2_9] Experiment A h=$h"
  python3 experiments/run_experiments.py A \
    --ckpt_base "$CKPT_BASE" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --opponent_set "$OPPONENT_SET" \
    --num_scenarios "$NUM_SCENARIOS" \
    --scenario_seed "$SCENARIO_SEED" \
    --env_seed_base "$ENV_SEED_BASE" \
    --self_seed_base "$SELF_SEED_BASE" \
    --rollout_depth "$ROLLOUT_DEPTH" \
    --num_rollouts "$NUM_ROLLOUTS" \
    --K_goal_max "$K_GOAL_MAX" \
    --hdbscan_h "$h" \
    --device "$DEVICE" \
    --output_dir "${OUT_ROOT}/A_h${h}"
}
export -f run_A_one
export OUT_ROOT CKPT_BASE OPPONENT_SET_DIR OPPONENT_SET NUM_SCENARIOS SCENARIO_SEED ENV_SEED_BASE SELF_SEED_BASE ROLLOUT_DEPTH NUM_ROLLOUTS K_GOAL_MAX DEVICE

HS=(2 3 4 5 6 7 8 9)
if command -v parallel >/dev/null 2>&1; then
  printf "%s\n" "${HS[@]}" | parallel -j "${JOBS}" --line-buffer run_A_one {}
else
  printf "%s\n" "${HS[@]}" | xargs -n 1 -P "${JOBS}" -I {} bash -lc 'run_A_one "$@"' _ {}
fi

echo "[expA_h2_9] DONE: $OUT_ROOT"


