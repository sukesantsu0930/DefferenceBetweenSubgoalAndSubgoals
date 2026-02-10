#!/usr/bin/env bash
set -euo pipefail

# Run additional training runs for h in {2..9} excluding 5, for BOTH uni and multi:
#   base ep45000 + ~5k episodes, warmup_episodes=0, fixed opponents from pretraining.
#
# This is intended to be used after you already ran h=5 once.
#
# Usage:
#   cd Predator_Prey
#   bash run_additional_h2_9_except5.sh
#
# Optional env vars:
#   DEVICE=cuda|cpu
#   NUM_WORKERS=4
#   EPISODES_PER_WORKER=4
#   MAX_STEPS=200
#   OPPONENT_SET_DIR=checkpoints/pretraining/fixed_opponents
#   BASE_CKPT=checkpoints/main_training/base_shared_50k/ep45000/models.pt
#   TOTAL_EPISODES=5000
#   SKIP_IF_EXISTS=1   # if set to 1, skip runs where latest/models.pt already exists

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EPISODES_PER_WORKER="${EPISODES_PER_WORKER:-4}"
MAX_STEPS="${MAX_STEPS:-200}"
OPPONENT_SET_DIR="${OPPONENT_SET_DIR:-checkpoints/pretraining/fixed_opponents}"
BASE_CKPT="${BASE_CKPT:-checkpoints/main_training/base_shared_50k/ep45000/models.pt}"
TOTAL_EPISODES="${TOTAL_EPISODES:-5000}"
SKIP_IF_EXISTS="${SKIP_IF_EXISTS:-1}"

DENOM=$(( NUM_WORKERS * EPISODES_PER_WORKER ))
if [[ "$DENOM" -le 0 ]]; then
  echo "ERROR: NUM_WORKERS * EPISODES_PER_WORKER must be > 0" >&2
  exit 1
fi
NUM_ITER=$(( (TOTAL_EPISODES + DENOM - 1) / DENOM ))

if [[ ! -f "$BASE_CKPT" ]]; then
  echo "ERROR: base checkpoint not found: $BASE_CKPT" >&2
  exit 1
fi
if [[ ! -d "$OPPONENT_SET_DIR" ]]; then
  echo "ERROR: opponent_set_dir not found: $OPPONENT_SET_DIR" >&2
  exit 1
fi

HS=(2 3 4 6 7 8 9)
MODES=(uni multi)

echo "[add_h2_9_except5] device=$DEVICE num_workers=$NUM_WORKERS episodes_per_worker=$EPISODES_PER_WORKER denom=$DENOM"
echo "[add_h2_9_except5] total_episodes=$TOTAL_EPISODES -> num_iterations=$NUM_ITER"
echo "[add_h2_9_except5] base_ckpt=$BASE_CKPT"
echo "[add_h2_9_except5] opponent_set_dir=$OPPONENT_SET_DIR"
echo "[add_h2_9_except5] hs=(${HS[*]}) modes=(${MODES[*]})"

mkdir -p checkpoints/main_training

run_one() {
  local mode="$1"
  local h="$2"
  local run_dir="checkpoints/main_training/${mode}_add_from_ep45000_5k_h${h}"
  local ckpt_dir="${run_dir}/latest"
  local done_file="${ckpt_dir}/models.pt"

  if [[ "$SKIP_IF_EXISTS" == "1" && -f "$done_file" ]]; then
    echo "[add_h2_9_except5] SKIP ${mode} h=${h} (already exists: ${done_file})"
    return
  fi

  mkdir -p "$run_dir"
  echo "[add_h2_9_except5] RUN ${mode} h=${h} -> ${run_dir}"
  python3 train_phase1_mp.py \
    --mode "$mode" \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --episodes_per_worker "$EPISODES_PER_WORKER" \
    --num_iterations "$NUM_ITER" \
    --max_steps_per_episode "$MAX_STEPS" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --base_model_ckpt "$BASE_CKPT" \
    --warmup_episodes 0 \
    --hdbscan_h "$h" \
    --ckpt_dir "$ckpt_dir" \
    --log_every_episodes "$DENOM" \
    2>&1 | tee "${run_dir}/run.log"
}

for mode in "${MODES[@]}"; do
  for h in "${HS[@]}"; do
    run_one "$mode" "$h"
  done
done

echo "[add_h2_9_except5] DONE"


