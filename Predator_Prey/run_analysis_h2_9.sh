#!/usr/bin/env bash
set -euo pipefail

# Run Experiment A (h=2..9) then Experiment B (h=2..9).
#
# Usage:
#   cd Predator_Prey
#   bash run_analysis_h2_9.sh
#
# Optional env vars: same as run_experiment_A_h2_9.sh and run_experiment_B_h2_9.sh

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "[analysis_h2_9] Running Experiment A (h=2..9)..."
bash run_experiment_A_h2_9.sh

echo "[analysis_h2_9] Running Experiment B (h=2..9)..."
bash run_experiment_B_h2_9.sh

echo "[analysis_h2_9] DONE"

