"""
共通Opponent Setローダー

TSOMとMBOMの両方から使用可能な、固定opponent setのローダー。
"""

from pathlib import Path
from typing import Dict, List, Optional

import torch

_DEFAULT_OPPONENT_SET_DIR = (
    Path(__file__).resolve().parents[1] / "checkpoints" / "pretraining" / "fixed_opponents"
)


def load_opponent_set(
    set_type: str,
    opponent_set_dir: str = str(_DEFAULT_OPPONENT_SET_DIR),
    indices: Optional[List[int]] = None,
    device: str = "cpu",
) -> List[Dict]:
    """
    固定opponent setをロードする。

    Args:
        set_type: "training", "validation", "test" のいずれか
        opponent_set_dir: Opponent setのルートディレクトリ
        indices: 読み込むopponentのインデックス（Noneの場合は全件）
        device: デバイス（cpu/cuda）

    Returns:
        List of opponent checkpoints. 各要素は:
        {
            "state_dict": state_dict,
            "seed": seed,
            "checkpoint_index": checkpoint_index,
            "set_type": set_type,
            "episode": episode,
        }
    """
    base_dir = Path(opponent_set_dir)

    if set_type == "training":
        target_dir = base_dir / "training"
        expected_count = 8
    elif set_type == "validation":
        target_dir = base_dir / "validation"
        expected_count = 0
    elif set_type == "test":
        target_dir = base_dir / "test"
        expected_count = 2
    else:
        raise ValueError(
            f"Invalid set_type: {set_type}. Must be 'training', 'validation', or 'test'."
        )

    if not target_dir.exists():
        raise FileNotFoundError(
            f"Opponent set directory not found: {target_dir}\n"
            f"- Expected layout: <opponent_set_dir>/{set_type}/*.pt\n"
            f"- Given opponent_set_dir={base_dir}\n"
            f"- Tip: run create_fixed_opponent_set.py to generate it under Predator_Prey/checkpoints/fixed_opponents/"
        )

    # すべてのチェックポイントファイルを取得（ソート）
    checkpoint_files = sorted(target_dir.glob("*.pt"))

    if len(checkpoint_files) != expected_count:
        # 警告を出して続行（評価スクリプトなどで部分的なセットを評価する場合がある）
        import warnings

        warnings.warn(
            f"Expected {expected_count} opponents in {set_type} set, "
            f"but found {len(checkpoint_files)} files in {target_dir}. "
            f"Proceeding with available files.",
            UserWarning,
        )

    # インデックス指定があればフィルタ
    if indices is not None:
        checkpoint_files = [
            checkpoint_files[i] for i in indices if 0 <= i < len(checkpoint_files)
        ]

    opponents = []
    for ckpt_file in checkpoint_files:
        ckpt = torch.load(ckpt_file, map_location=device)
        opponents.append(ckpt)

    return opponents


def get_opponent_set_size(
    set_type: str, opponent_set_dir: str = str(_DEFAULT_OPPONENT_SET_DIR)
) -> int:
    """
    各セットのサイズを返す。

    Args:
        set_type: "training", "validation", "test" のいずれか
        opponent_set_dir: Opponent setのルートディレクトリ

    Returns:
        セットサイズ（training=200, validation=30, test=30）
    """
    base_dir = Path(opponent_set_dir)

    if set_type == "training":
        target_dir = base_dir / "training"
        expected_count = 200
    elif set_type == "validation":
        target_dir = base_dir / "validation"
        expected_count = 30
    elif set_type == "test":
        target_dir = base_dir / "test"
        expected_count = 30
    else:
        raise ValueError(
            f"Invalid set_type: {set_type}. Must be 'training', 'validation', or 'test'."
        )

    if not target_dir.exists():
        return 0

    checkpoint_files = list(target_dir.glob("*.pt"))
    return len(checkpoint_files)


def convert_tsom_opponent_to_mbom_format(
    tsom_state_dict: Dict[str, torch.Tensor],
    state_dim: int,
    action_dim: int,
    hidden_layers: List[int] = [64, 32],
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    TSOM形式のopponent state_dictをMBOM形式（a_netのみ）に変換する。

    TSOM: OpponentPolicy (単一ネットワーク)
    MBOM: a_net (actor network only, v_netは不要)

    注意: アーキテクチャが同じ（MLP with [64, 32] hidden）なので、直接コピーできる。

    Args:
        tsom_state_dict: TSOM OpponentPolicy の state_dict
        state_dim: 状態次元
        action_dim: 行動次元
        hidden_layers: 隠れ層サイズ

    Returns:
        {"a_net": state_dict_for_a_net}
    """
    # TSOMのOpponentPolicyとMBOMのa_netは同じアーキテクチャなので、
    # state_dictをそのまま使える
    return {"a_net": tsom_state_dict}


def convert_mbom_opponent_to_tsom_format(
    mbom_a_net_state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    MBOM形式（a_netのみ）のopponent state_dictをTSOM形式に変換する。

    Args:
        mbom_a_net_state_dict: MBOM a_net の state_dict

    Returns:
        TSOM OpponentPolicy の state_dict
    """
    # アーキテクチャが同じなので、そのまま使える
    return mbom_a_net_state_dict
