"""
Opponent Setの性能を簡単に評価するスクリプト

各opponent policyをランダムなprey policyと対戦させて、
平均リターン、分散、最大値、最小値などの統計情報を表示します。
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.policy import OpponentPolicy, select_action_and_log_prob

# Common opponent loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate opponent set performance with random prey policy"
    )
    parser.add_argument(
        "--opponent_set_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent / "checkpoints" / "fixed_opponents"
        ),
        help="Directory containing opponent set (training/validation/test subdirs)",
    )
    parser.add_argument(
        "--set_type",
        type=str,
        choices=["training", "validation", "test", "all"],
        default="all",
        help="Which set to evaluate (default: all)",
    )
    parser.add_argument(
        "--num_episodes_per_opponent",
        type=int,
        default=50,
        help="Number of episodes per opponent policy",
    )
    parser.add_argument(
        "--max_steps_per_episode",
        type=int,
        default=200,
        help="Maximum steps per episode",
    )
    parser.add_argument(
        "--num_sample_opponents",
        type=int,
        default=None,
        help="Number of opponents to sample for evaluation (None = evaluate all)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device (cpu/cuda)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    return parser.parse_args()


def evaluate_opponent(
    opponent_policy: OpponentPolicy,
    env: OpenAIMPEPredatorPreyEnv,
    num_episodes: int,
    max_steps: int,
    device: str,
) -> List[float]:
    """
    単一のopponent policyを評価し、各エピソードのリターンを返す。

    Preyはランダムな行動を取る。
    """
    opponent_policy.eval()
    opponent_policy.to(device)

    returns = []

    for ep in range(num_episodes):
        state = env.reset()
        episode_return = 0.0
        done = False
        step_count = 0

        while not done and step_count < max_steps:
            # Prey: ランダムな行動
            a_prey = np.random.randint(0, env.n_action_prey)

            # Opponent: 現在のポリシーから行動を選択
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                opp_dist = opponent_policy(state_tensor)
                a_opp, _ = select_action_and_log_prob(opp_dist)
                # Support multi-predator: action tensor can be [1] or [1, P]
                a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

            # 環境をステップ（新インターフェースは a_opp を明示的に返す）
            step_out = env.step(a_prey, a_opp_vec)
            if isinstance(step_out, tuple) and len(step_out) == 5:
                next_state, r_prey, a_opp_taken, done, info = step_out
            elif isinstance(step_out, tuple) and len(step_out) == 4:
                next_state, r_prey, done, info = step_out
                a_opp_taken = a_opp_vec
            else:
                raise ValueError(f"Unexpected env.step output length: {len(step_out)}")
            # Opponent rewardはinfo辞書から取得
            r_opp = info.get("r_opp", 0.0)
            episode_return += r_opp
            state = next_state
            step_count += 1

        returns.append(episode_return)

    return returns


def evaluate_opponent_set(
    opponent_set_dir: str,
    set_type: str,
    num_episodes_per_opponent: int,
    max_steps_per_episode: int,
    num_sample_opponents: int = None,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, float]:
    """Opponent setを評価し、統計情報を返す。"""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 環境を作成
    env = OpenAIMPEPredatorPreyEnv(max_steps=max_steps_per_episode)
    state_dim = env.n_state
    opp_action_dim = env.n_action_predator
    n_predators = env.n_predators

    # Opponent setをロード
    print(f"\n{'='*70}")
    print(f"Evaluating {set_type} opponent set")
    print(f"{'='*70}")
    print(f"Loading opponents from {opponent_set_dir}...")

    if set_type == "all":
        # すべてのセットを評価
        all_returns = []
        for st in ["training", "validation", "test"]:
            try:
                opponent_data_list = load_opponent_set(
                    set_type=st,
                    opponent_set_dir=opponent_set_dir,
                    indices=None,
                    device=device,
                )

                if num_sample_opponents is not None and num_sample_opponents < len(
                    opponent_data_list
                ):
                    # ランダムサンプリング
                    sample_indices = np.random.choice(
                        len(opponent_data_list),
                        size=num_sample_opponents,
                        replace=False,
                    )
                    opponent_data_list = [opponent_data_list[i] for i in sample_indices]

                print(f"\n[{st}] Evaluating {len(opponent_data_list)} opponents...")

                for idx, opp_data in enumerate(opponent_data_list):
                    # Opponent policyを作成してロード
                    opp_policy = OpponentPolicy(
                        state_dim=state_dim,
                        action_dim=opp_action_dim,
                        n_predators=n_predators,
                    )
                    opp_policy.load_state_dict(opp_data["state_dict"])

                    # 評価
                    returns = evaluate_opponent(
                        opp_policy,
                        env,
                        num_episodes_per_opponent,
                        max_steps_per_episode,
                        device,
                    )
                    all_returns.extend(returns)

                    if (idx + 1) % 10 == 0:
                        print(
                            f"  [{st}] Progress: {idx + 1}/{len(opponent_data_list)} opponents evaluated"
                        )

                print(f"[{st}] Completed: {len(opponent_data_list)} opponents")
            except FileNotFoundError:
                print(f"[{st}] Directory not found, skipping...")
                continue

        returns = all_returns
    else:
        # 単一のセットを評価
        opponent_data_list = load_opponent_set(
            set_type=set_type,
            opponent_set_dir=opponent_set_dir,
            indices=None,
            device=device,
        )

        if num_sample_opponents is not None and num_sample_opponents < len(
            opponent_data_list
        ):
            # ランダムサンプリング
            sample_indices = np.random.choice(
                len(opponent_data_list), size=num_sample_opponents, replace=False
            )
            opponent_data_list = [opponent_data_list[i] for i in sample_indices]

        print(f"Loaded {len(opponent_data_list)} opponents (expected may differ)")
        print(f"Evaluating each opponent with {num_episodes_per_opponent} episodes...")

        returns = []
        for idx, opp_data in enumerate(opponent_data_list):
            # Opponent policyを作成してロード
            opp_policy = OpponentPolicy(
                state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
            )
            opp_policy.load_state_dict(opp_data["state_dict"])

            # 評価
            opp_returns = evaluate_opponent(
                opp_policy,
                env,
                num_episodes_per_opponent,
                max_steps_per_episode,
                device,
            )
            returns.extend(opp_returns)

            if (idx + 1) % 10 == 0:
                print(
                    f"  Progress: {idx + 1}/{len(opponent_data_list)} opponents evaluated"
                )

    # 統計情報を計算
    returns_array = np.array(returns)
    stats = {
        "mean": float(np.mean(returns_array)),
        "std": float(np.std(returns_array)),
        "min": float(np.min(returns_array)),
        "max": float(np.max(returns_array)),
        "median": float(np.median(returns_array)),
        "q25": float(np.percentile(returns_array, 25)),
        "q75": float(np.percentile(returns_array, 75)),
        "num_samples": len(returns),
    }

    return stats


def main():
    args = parse_args()

    stats = evaluate_opponent_set(
        opponent_set_dir=args.opponent_set_dir,
        set_type=args.set_type,
        num_episodes_per_opponent=args.num_episodes_per_opponent,
        max_steps_per_episode=args.max_steps_per_episode,
        num_sample_opponents=args.num_sample_opponents,
        device=args.device,
        seed=args.seed,
    )

    # 結果を表示
    print(f"\n{'='*70}")
    print(f"Evaluation Results")
    print(f"{'='*70}")
    print(f"Set type: {args.set_type}")
    print(f"Episodes per opponent: {args.num_episodes_per_opponent}")
    print(f"Total samples: {stats['num_samples']}")
    print(f"\nOpponent Return Statistics:")
    print(f"  Mean:   {stats['mean']:.3f}")
    print(f"  Std:    {stats['std']:.3f}")
    print(f"  Min:    {stats['min']:.3f}")
    print(f"  Max:    {stats['max']:.3f}")
    print(f"  Median: {stats['median']:.3f}")
    print(f"  Q25:    {stats['q25']:.3f}")
    print(f"  Q75:    {stats['q75']:.3f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
