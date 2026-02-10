#!/usr/bin/env bash
set -euo pipefail

# Run Experiment C: base/uncond/cond comparison (no goal inference, fast).
#
# Usage:
#   cd Predator_Prey
#   bash run_experiment_C.sh
#
# Optional env vars:
#   DEVICE=cuda|cpu
#   CKPT_BASE_45K=checkpoints/main_training/base_shared_50k/ep45000/models.pt
#   CKPT_BASE_50K=checkpoints/main_training/base_shared_50k/ep50000/models.pt
#   CKPT_UNCOND=checkpoints/main_training/uncond_50k/ep50000/models.pt
#   CKPT_COND=checkpoints/main_training/cond_50k/ep50000/models.pt
#   OPPONENT_SET_DIR=checkpoints/pretraining/fixed_opponents
#   OPPONENT_SET=test|training
#   NUM_SCENARIOS=1000
#   SCENARIO_SEED=0
#   ENV_SEED_BASE=0
#   SELF_SEED_BASE=0
#   OUT_DIR=experiments_outputs/expC_<timestamp>
#
# Output:
#   <OUT_DIR>/episodes.csv
#   <OUT_DIR>/summary.json

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DEVICE="${DEVICE:-cuda}"
CKPT_BASE_45K="${CKPT_BASE_45K:-checkpoints/main_training/base_shared_50k/ep45000/models.pt}"
CKPT_BASE_50K="${CKPT_BASE_50K:-checkpoints/main_training/base_shared_50k/ep50000/models.pt}"
CKPT_UNCOND="${CKPT_UNCOND:-checkpoints/main_training/uncond_50k/ep50000/models.pt}"
CKPT_COND="${CKPT_COND:-checkpoints/main_training/cond_50k/ep50000/models.pt}"
OPPONENT_SET_DIR="${OPPONENT_SET_DIR:-checkpoints/pretraining/fixed_opponents}"
OPPONENT_SET="${OPPONENT_SET:-test}"

NUM_SCENARIOS="${NUM_SCENARIOS:-1000}"
SCENARIO_SEED="${SCENARIO_SEED:-0}"
ENV_SEED_BASE="${ENV_SEED_BASE:-0}"
SELF_SEED_BASE="${SELF_SEED_BASE:-0}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-experiments_outputs/expC_${STAMP}}"
mkdir -p "$OUT_DIR"

if [[ ! -f "$CKPT_BASE_45K" ]]; then
  echo "ERROR: CKPT_BASE_45K not found: $CKPT_BASE_45K" >&2
  exit 1
fi
if [[ ! -f "$CKPT_BASE_50K" ]]; then
  echo "ERROR: CKPT_BASE_50K not found: $CKPT_BASE_50K" >&2
  exit 1
fi
if [[ ! -f "$CKPT_UNCOND" ]]; then
  echo "ERROR: CKPT_UNCOND not found: $CKPT_UNCOND" >&2
  exit 1
fi
if [[ ! -f "$CKPT_COND" ]]; then
  echo "ERROR: CKPT_COND not found: $CKPT_COND" >&2
  exit 1
fi
if [[ ! -d "$OPPONENT_SET_DIR" ]]; then
  echo "ERROR: OPPONENT_SET_DIR not found: $OPPONENT_SET_DIR" >&2
  exit 1
fi

echo "[expC] out_dir=$OUT_DIR"
echo "[expC] device=$DEVICE opponent_set=$OPPONENT_SET"
echo "[expC] ckpt_base_45k=$CKPT_BASE_45K"
echo "[expC] ckpt_base_50k=$CKPT_BASE_50K"
echo "[expC] ckpt_uncond=$CKPT_UNCOND"
echo "[expC] ckpt_cond=$CKPT_COND"
echo "[expC] opponent_set_dir=$OPPONENT_SET_DIR"
echo "[expC] num_scenarios=$NUM_SCENARIOS"

python3 experiments/run_experiments.py C \
  --ckpt_base_45k "$CKPT_BASE_45K" \
  --ckpt_base_50k "$CKPT_BASE_50K" \
  --ckpt_uncond "$CKPT_UNCOND" \
  --ckpt_cond "$CKPT_COND" \
  --opponent_set_dir "$OPPONENT_SET_DIR" \
  --opponent_set "$OPPONENT_SET" \
  --num_scenarios "$NUM_SCENARIOS" \
  --scenario_seed "$SCENARIO_SEED" \
  --env_seed_base "$ENV_SEED_BASE" \
  --self_seed_base "$SELF_SEED_BASE" \
  --device "$DEVICE" \
  --output_dir "$OUT_DIR"

echo "[expC] DONE: $OUT_DIR"

