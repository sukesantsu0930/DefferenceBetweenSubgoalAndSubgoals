#!/usr/bin/env bash
set -euo pipefail

# Run additional-training HDBSCAN sweep for:
#   1) reverse_uni
#   2) reverse_multi
#
# Run from Predator_Prey/ (or anywhere; script will cd to its dir).
#
# Optional env vars:
#   - PYTHON: python executable (default: python3)
#   - DEVICE: torch device (default: cuda)
#   - BASE_MODEL_CKPT: base checkpoint path (models.pt or dir containing ep*/models.pt)
#       default: checkpoints/main_training/base_shared_50k
#   - BASE_EPISODE: which base ep to use when BASE_MODEL_CKPT is a directory (default: 45000)
#   - TOTAL_EPISODES: per-run episodes (default: 5000)
#   - SAVE_GOAL_CLUSTERS: set to 1 to pass --save_goal_clusters (default: 1)
#   - DRY_RUN: set to 1 to pass --dry_run to the launcher (default: 0)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
BASE_MODEL_CKPT="${BASE_MODEL_CKPT:-checkpoints/main_training/base_shared_50k}"
BASE_EPISODE="${BASE_EPISODE:-45000}"
TOTAL_EPISODES="${TOTAL_EPISODES:-5000}"
SAVE_GOAL_CLUSTERS="${SAVE_GOAL_CLUSTERS:-1}"
DRY_RUN="${DRY_RUN:-0}"

COMMON_ARGS=(
  --base_model_ckpt "${BASE_MODEL_CKPT}"
  --base_episode "${BASE_EPISODE}"
  --total_episodes "${TOTAL_EPISODES}"
  --device "${DEVICE}"
)

if [[ "${SAVE_GOAL_CLUSTERS}" == "1" ]]; then
  COMMON_ARGS+=(--save_goal_clusters)
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  COMMON_ARGS+=(--dry_run)
fi

echo "[run_additional_reverse_sweep.sh] cwd=${PWD}"
echo "[run_additional_reverse_sweep.sh] PYTHON=${PYTHON}"
echo "[run_additional_reverse_sweep.sh] DEVICE=${DEVICE}"
echo "[run_additional_reverse_sweep.sh] BASE_MODEL_CKPT=${BASE_MODEL_CKPT}"
echo "[run_additional_reverse_sweep.sh] BASE_EPISODE=${BASE_EPISODE}"
echo "[run_additional_reverse_sweep.sh] TOTAL_EPISODES=${TOTAL_EPISODES}"
echo "[run_additional_reverse_sweep.sh] SAVE_GOAL_CLUSTERS=${SAVE_GOAL_CLUSTERS}"
echo "[run_additional_reverse_sweep.sh] DRY_RUN=${DRY_RUN}"
echo

echo "[run_additional_reverse_sweep.sh] === reverse_uni sweep ==="
"${PYTHON}" run_additional_sweep.py --mode reverse_uni "${COMMON_ARGS[@]}"

echo
echo "[run_additional_reverse_sweep.sh] === reverse_multi sweep ==="
"${PYTHON}" run_additional_sweep.py --mode reverse_multi "${COMMON_ARGS[@]}"

echo
echo "[run_additional_reverse_sweep.sh] DONE"


