#!/bin/bash
# 既存の学習済みチェックポイントを削除するスクリプト

set -e

echo "Cleaning up old checkpoints..."

# TSOM側のチェックポイント
if [ -d "checkpoints/phase1" ]; then
    echo "Removing TSOM Phase1 checkpoints..."
    rm -rf checkpoints/phase1
fi

if [ -d "checkpoints/phase2" ]; then
    echo "Removing TSOM Phase2 checkpoints..."
    rm -rf checkpoints/phase2
fi

# MBOM側のチェックポイント
if [ -d "MBOM-main/checkpoints/pretrain_prey_mp" ]; then
    echo "Removing MBOM pretrain checkpoints..."
    rm -rf MBOM-main/checkpoints/pretrain_prey_mp
fi

if [ -d "MBOM-main/checkpoints/train_mbom_predator_prey" ]; then
    echo "Removing MBOM MBOM training checkpoints..."
    rm -rf MBOM-main/checkpoints/train_mbom_predator_prey
fi

if [ -d "MBOM-main/models" ]; then
    echo "Removing MBOM models..."
    rm -rf MBOM-main/models
fi

echo "Cleanup completed!"
echo "Note: Fixed opponent set at checkpoints/fixed_opponents/ is preserved."

