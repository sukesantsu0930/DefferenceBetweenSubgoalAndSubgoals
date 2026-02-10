#!/usr/bin/env bash
set -euo pipefail

# Runs the 5 main trainings in order:
#   1) base (50k)
#   2) uncond (50k)
#   3) cond (50k)
#   4) uni additional from base ep45000 (+~5k)
#   5) multi additional from base ep45000 (+~5k)
#
# Assumes fixed opponents were created under:
#   checkpoints/pretraining/fixed_opponents
#
# Usage:
#   cd Predator_Prey
#   bash run_main_training_all.sh
#
# Optional env vars:
#   DEVICE=cuda|cpu
#   NUM_WORKERS=4
#   EPISODES_PER_WORKER=4
#   MAX_STEPS=200
#   OPPONENT_SET_DIR=checkpoints/pretraining/fixed_opponents
#   HDBSCAN_H=5

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EPISODES_PER_WORKER="${EPISODES_PER_WORKER:-4}"
MAX_STEPS="${MAX_STEPS:-200}"
OPPONENT_SET_DIR="${OPPONENT_SET_DIR:-checkpoints/pretraining/fixed_opponents}"
HDBSCAN_H="${HDBSCAN_H:-5}"

DENOM=$(( NUM_WORKERS * EPISODES_PER_WORKER ))
if [[ "$DENOM" -le 0 ]]; then
  echo "ERROR: NUM_WORKERS * EPISODES_PER_WORKER must be > 0" >&2
  exit 1
fi

# 50,000 episodes
NUM_ITER_50K=$(( (50000 + DENOM - 1) / DENOM ))
# ~5,000 episodes (we will meet/exceed)
NUM_ITER_5K=$(( (5000 + DENOM - 1) / DENOM ))

echo "[run_all] device=$DEVICE num_workers=$NUM_WORKERS episodes_per_worker=$EPISODES_PER_WORKER denom=$DENOM"
echo "[run_all] num_iter_50k=$NUM_ITER_50K | num_iter_5k=$NUM_ITER_5K | hdbscan_h=$HDBSCAN_H"
echo "[run_all] opponent_set_dir=$OPPONENT_SET_DIR"

mkdir -p checkpoints/main_training

run_base() {
  mkdir -p checkpoints/main_training/base_shared_50k
  python3 train_base_model_shared.py \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --episodes_per_worker "$EPISODES_PER_WORKER" \
    --num_iterations "$NUM_ITER_50K" \
    --max_steps_per_episode "$MAX_STEPS" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --ckpt_dir checkpoints/main_training/base_shared_50k/latest \
    --log_every_episodes "$DENOM" \
    2>&1 | tee checkpoints/main_training/base_shared_50k/run.log
}

run_uncond() {
  mkdir -p checkpoints/main_training/uncond_50k
  python3 train_phase1_mp.py \
    --mode uncond \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --episodes_per_worker "$EPISODES_PER_WORKER" \
    --num_iterations "$NUM_ITER_50K" \
    --max_steps_per_episode "$MAX_STEPS" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --ckpt_dir checkpoints/main_training/uncond_50k/latest \
    --log_every_episodes "$DENOM" \
    2>&1 | tee checkpoints/main_training/uncond_50k/run.log
}

run_cond() {
  mkdir -p checkpoints/main_training/cond_50k
  python3 train_phase1_mp.py \
    --mode cond \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --episodes_per_worker "$EPISODES_PER_WORKER" \
    --num_iterations "$NUM_ITER_50K" \
    --max_steps_per_episode "$MAX_STEPS" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --ckpt_dir checkpoints/main_training/cond_50k/latest \
    --log_every_episodes "$DENOM" \
    2>&1 | tee checkpoints/main_training/cond_50k/run.log
}

run_uni_additional_45k_5k() {
  local BASE_CKPT="checkpoints/main_training/base_shared_50k/ep45000/models.pt"
  if [[ ! -f "$BASE_CKPT" ]]; then
    echo "ERROR: base checkpoint not found: $BASE_CKPT" >&2
    echo "Did base training finish and produce ep45000/?" >&2
    exit 1
  fi
  mkdir -p checkpoints/main_training/uni_add_from_ep45000_5k_h${HDBSCAN_H}
  python3 train_phase1_mp.py \
    --mode uni \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --episodes_per_worker "$EPISODES_PER_WORKER" \
    --num_iterations "$NUM_ITER_5K" \
    --max_steps_per_episode "$MAX_STEPS" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --base_model_ckpt "$BASE_CKPT" \
    --warmup_episodes 0 \
    --hdbscan_h "$HDBSCAN_H" \
    --ckpt_dir "checkpoints/main_training/uni_add_from_ep45000_5k_h${HDBSCAN_H}/latest" \
    --log_every_episodes "$DENOM" \
    2>&1 | tee "checkpoints/main_training/uni_add_from_ep45000_5k_h${HDBSCAN_H}/run.log"
}

run_multi_additional_45k_5k() {
  local BASE_CKPT="checkpoints/main_training/base_shared_50k/ep45000/models.pt"
  if [[ ! -f "$BASE_CKPT" ]]; then
    echo "ERROR: base checkpoint not found: $BASE_CKPT" >&2
    echo "Did base training finish and produce ep45000/?" >&2
    exit 1
  fi
  mkdir -p checkpoints/main_training/multi_add_from_ep45000_5k_h${HDBSCAN_H}
  python3 train_phase1_mp.py \
    --mode multi \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --episodes_per_worker "$EPISODES_PER_WORKER" \
    --num_iterations "$NUM_ITER_5K" \
    --max_steps_per_episode "$MAX_STEPS" \
    --opponent_set_dir "$OPPONENT_SET_DIR" \
    --base_model_ckpt "$BASE_CKPT" \
    --warmup_episodes 0 \
    --hdbscan_h "$HDBSCAN_H" \
    --ckpt_dir "checkpoints/main_training/multi_add_from_ep45000_5k_h${HDBSCAN_H}/latest" \
    --log_every_episodes "$DENOM" \
    2>&1 | tee "checkpoints/main_training/multi_add_from_ep45000_5k_h${HDBSCAN_H}/run.log"
}

echo "[run_all] 1/5 base"
run_base
echo "[run_all] 2/5 uncond"
run_uncond
echo "[run_all] 3/5 cond"
run_cond
echo "[run_all] 4/5 uni additional (45k+5k)"
run_uni_additional_45k_5k
echo "[run_all] 5/5 multi additional (45k+5k)"
run_multi_additional_45k_5k

echo "[run_all] DONE"


