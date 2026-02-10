"""
固定Opponent Set作成スクリプト（Reward Randomization (RPG)対応、マルチプロセス対応）

変更後の方針（2026-01）:
- fixed_opponents を作る際、Prey はランダムではなく、単純な PPO エージェント π(a|s) を同時学習して用いる。
- 10回の独立したPPO実行（seed=0-9）は維持しつつ、ディスクへは各seedの「終端」1つだけを保存する。
- 出力は 10体のみ:
  - training: 8体（seed 0..7）
  - test: 2体（seed 8..9）
  - validation: 空（ディレクトリだけ作成）
"""

import argparse
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

# TSOM側のimport
sys.path.insert(0, str(Path(__file__).parent))
from tsom.algorithms.ppo import PPOConfig, PPOTrainer, PPOValueNet
from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.policy import (
    OpponentPolicy,
    PreyPolicyUnconditional,
    select_action_and_log_prob,
)


def worker_process(
    worker_id: int,
    seed: int,
    num_workers: int,
    episodes_per_worker: int,
    max_steps_per_episode: int,
    reward_weights: Dict[str, float],
    param_queue: mp.Queue,
    data_queue: mp.Queue,
) -> None:
    """
    並列環境ワーカー:
    - 自前の PredatorPreyEnv を持つ
    - Reward Randomization: 親プロセスから受け取ったリワード重みを使用
    - 親プロセスから受け取ったopponent policyパラメータでエピソードをロールアウト
    - エピソードデータを親に返す
    """
    device = torch.device("cpu")  # ワーカーはCPUで実行

    # Reward Randomization: 環境にリワード重みを設定
    env = OpenAIMPEPredatorPreyEnv(
        max_steps=max_steps_per_episode,
        reward_weights=reward_weights,
        opp_reward_mode="randomized",
    )
    state_dim = env.n_state
    opp_action_dim = env.n_action_predator
    n_predators = env.n_predators

    # ローカルのopponent policy（親からパラメータを受け取る）
    opp_policy = OpponentPolicy(
        state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
    ).to(device)

    # Prey policy π(a|s)（親からパラメータを受け取る）
    prey_policy = PreyPolicyUnconditional(
        state_dim=state_dim, action_dim=env.n_action_prey
    ).to(device)

    while True:
        msg = param_queue.get()
        cmd = msg.get("cmd", None)
        if cmd == "exit":
            break

        if cmd != "run":
            continue

        # 親からパラメータを受け取る
        opp_policy.load_state_dict(msg["opponent_policy"])
        prey_policy.load_state_dict(msg["prey_policy"])

        worker_episodes = []

        for _ in range(episodes_per_worker):
            s = env.reset()
            done = False

            ep_states = []
            ep_actions = []
            ep_logps = []
            ep_rewards = []
            ep_dones = []
            ep_prey_actions = []
            ep_prey_logps = []
            ep_prey_rewards = []

            steps = 0
            ep_ret = 0.0
            ep_ret_prey = 0.0

            while not done and steps < max_steps_per_episode:
                s_tensor = torch.tensor(
                    s, dtype=torch.float32, device=device
                ).unsqueeze(0)

                # Prey action
                prey_dist = prey_policy(s_tensor)
                a_prey_tensor, logp_prey = select_action_and_log_prob(prey_dist)  # [1]
                a_prey = int(a_prey_tensor.item())

                # Opponent action
                opp_dist = opp_policy(s_tensor)
                a_opp, logp_opp = select_action_and_log_prob(opp_dist)  # [1,P]
                a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

                step_out = env.step(a_prey, a_opp_vec)
                if isinstance(step_out, tuple) and len(step_out) == 5:
                    s_next, r_self, a_opp_taken, done, info = step_out
                elif isinstance(step_out, tuple) and len(step_out) == 4:
                    s_next, r_self, done, info = step_out
                    a_opp_taken = a_opp_vec
                else:
                    raise ValueError(
                        f"Unexpected env.step output length: {len(step_out)}"
                    )

                if isinstance(info, dict) and "r_opp" in info:
                    r_opp = float(info["r_opp"])
                else:
                    r_opp = -float(r_self) if isinstance(r_self, (int, float)) else -r_self

                ep_states.append(s)
                ep_actions.append(a_opp_taken)
                ep_logps.append(float(logp_opp.item()))
                ep_rewards.append(r_opp)
                ep_dones.append(float(done))
                ep_prey_actions.append(a_prey)
                ep_prey_logps.append(float(logp_prey.item()))
                ep_prey_rewards.append(float(r_self))

                s = s_next
                steps += 1
                ep_ret += r_opp
                ep_ret_prey += float(r_self)

            worker_episodes.append(
                {
                    "states": np.asarray(ep_states, dtype=np.float32),
                    "actions": np.asarray(ep_actions, dtype=np.int64),
                    "logps": np.asarray(ep_logps, dtype=np.float32),
                    "rewards": np.asarray(ep_rewards, dtype=np.float32),
                    "dones": np.asarray(ep_dones, dtype=np.float32),
                    "return": ep_ret,
                    "prey": {
                        "actions": np.asarray(ep_prey_actions, dtype=np.int64),
                        "logps": np.asarray(ep_prey_logps, dtype=np.float32),
                        "rewards": np.asarray(ep_prey_rewards, dtype=np.float32),
                        "return": ep_ret_prey,
                    },
                }
            )

        data_queue.put(worker_episodes)


def sample_reward_weights(seed: int) -> Dict[str, float]:
    """
    Reward Randomization (RPG): 各seedで異なるリワード重みをサンプリング

    Reward Randomization論文に基づき、リワード関数の重みをランダム化して
    多様なopponent戦略を発見する。

    Args:
        seed: Random seed for reproducibility

    Returns:
        reward_weights: Dictionary with reward weight parameters
    """
    rng = np.random.RandomState(seed=seed)

    # Reward Randomization (RPG): Reward weights for opponent (predator) rewards
    # According to the paper: R = {Rw : Rw(s, a1, a2; i) = φ(s, a1, a2; i)^T w, ||w||∞ ≤ Cmax}
    # The paper uses ||w||∞ ≤ Cmax where Cmax > 0, and notes that the optimal strategy
    # is invariant to the scale of the reward function.
    # We use Uniform[0.5, 1.5] to ensure reward scale compatibility with PPO training stability,
    # while maintaining diversity. This preserves the original reward structure (base weight = 1.0)
    # while allowing variation to discover diverse strategies.
    w_collision = float(rng.uniform(0.5, 1.5))
    w_boundary = float(rng.uniform(0.5, 1.5))
    w_distance = float(rng.uniform(0.5, 1.5))

    return {
        "collision": w_collision,
        "boundary": w_boundary,
        "distance_shape": w_distance,
    }


def train_opponent_policy_mp(
    seed: int,
    num_episodes: int,
    checkpoint_interval: int,
    device: str,
    num_workers: int,
    episodes_per_worker: int,
    reward_weights: Dict[str, float],
    training_checkpoints_per_seed: int = 20,
    validation_checkpoints_per_seed: int = 3,
    test_checkpoints_per_seed: int = 3,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    マルチプロセスで1つのseedでPPOを実行し、指定された間隔でチェックポイントを保存する。
    Reward Randomization (RPG) を適用: 指定されたリワード重みを使用。

    Args:
        seed: Random seed
        num_episodes: Number of episodes to train
        checkpoint_interval: Interval for saving checkpoints
        device: Device for training (cuda/cpu)
        num_workers: Number of parallel workers
        episodes_per_worker: Episodes per worker per iteration
        reward_weights: Reward weights for Reward Randomization
        training_checkpoints_per_seed: Number of training checkpoints per seed
        validation_checkpoints_per_seed: Number of validation checkpoints per seed
        test_checkpoints_per_seed: Number of test checkpoints per seed

    Returns:
        checkpoints: {checkpoint_index: {"state_dict": ..., "episode": ..., "reward_weights": ...}}
    """
    # シード設定
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    max_steps_per_episode = 200

    # メインプロセス側のモデル（GPU使用）
    # Reward Randomization: リワード重みを環境に設定
    env_ref = OpenAIMPEPredatorPreyEnv(
        max_steps=max_steps_per_episode,
        reward_weights=reward_weights,
        opp_reward_mode="randomized",
    )
    state_dim = env_ref.n_state
    opp_action_dim = env_ref.n_action_predator
    n_predators = env_ref.n_predators
    prey_action_dim = env_ref.n_action_prey

    opp_policy = OpponentPolicy(
        state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
    ).to(device)
    prey_policy = PreyPolicyUnconditional(
        state_dim=state_dim, action_dim=prey_action_dim
    ).to(device)

    # PPO setup
    ppo_cfg = PPOConfig()
    opp_value_net = PPOValueNet(state_dim=state_dim).to(device)
    opp_value_opt = torch.optim.Adam(
        opp_value_net.parameters(), lr=ppo_cfg.learning_rate
    )
    opp_ppo = PPOTrainer(cfg=ppo_cfg, value_net=opp_value_net, optimizer=opp_value_opt)
    opp_policy_opt = torch.optim.Adam(
        opp_policy.parameters(), lr=ppo_cfg.learning_rate
    )

    prey_value_net = PPOValueNet(state_dim=state_dim).to(device)
    prey_value_opt = torch.optim.Adam(
        prey_value_net.parameters(), lr=ppo_cfg.learning_rate
    )
    prey_ppo = PPOTrainer(
        cfg=ppo_cfg, value_net=prey_value_net, optimizer=prey_value_opt
    )
    prey_policy_opt = torch.optim.Adam(
        prey_policy.parameters(), lr=ppo_cfg.learning_rate
    )

    checkpoints = {}
    episode_returns = []
    prey_episode_returns = []

    # マルチプロセスセットアップ
    mp.set_start_method("spawn", force=True)
    param_queues: List[mp.Queue] = [mp.Queue(maxsize=1) for _ in range(num_workers)]
    data_queues: List[mp.Queue] = [mp.Queue(maxsize=1) for _ in range(num_workers)]

    workers = []
    for wid in range(num_workers):
        p = mp.Process(
            target=worker_process,
            args=(
                wid,
                seed,
                num_workers,
                episodes_per_worker,
                max_steps_per_episode,
                reward_weights,
                param_queues[wid],
                data_queues[wid],
            ),
        )
        p.start()
        workers.append(p)

    print(
        f"\n[Seed {seed}] Starting multi-process training with Reward Randomization (RPG)"
    )
    print(f"[Seed {seed}] Reward weights: {reward_weights}")
    print(
        f"[Seed {seed}] Episodes: {num_episodes}, Workers: {num_workers}, Episodes per worker per iteration: {episodes_per_worker}"
    )
    print(f"[Seed {seed}] Checkpoint interval: every {checkpoint_interval} episodes")

    start_time_seed = time.time()
    episode_count = 0
    prev_episode_count = 0  # 前回のエピソード数を記録（チェックポイント判定用）
    num_iterations = (num_episodes + num_workers * episodes_per_worker - 1) // (
        num_workers * episodes_per_worker
    )

    # Validation set用のチェックポイントエピソード数を計算（1/6, 2/6, 3/6地点）
    # Test set用のチェックポイントエピソード数を計算（1/3, 2/3, 3/3地点）
    # Training setと重複しないように、最寄りのcheckpoint_intervalの倍数を選ぶ
    validation_episode_candidates = [
        int(num_episodes / 6),  # 1/6地点
        int(num_episodes * 2 / 6),  # 2/6地点（1/3地点）
        int(num_episodes * 3 / 6),  # 3/6地点（1/2地点）
    ]
    test_episode_candidates = [
        int(num_episodes * 4 / 6),  # 4/6地点（2/3地点）
        int(num_episodes * 5 / 6),  # 5/6地点
        num_episodes,  # 6/6地点（最後）
    ]

    # 各候補をcheckpoint_intervalの倍数に丸める（Training setと重複しないように）
    validation_checkpoint_episodes = []
    test_checkpoint_episodes = []
    training_checkpoint_episodes = set()

    # まず、Training setのチェックポイントエピソード数を計算
    for ckpt_idx in range(1, training_checkpoints_per_seed + 1):
        ep = ckpt_idx * checkpoint_interval
        if ep <= num_episodes:
            training_checkpoint_episodes.add(ep)

    # Validation set用のチェックポイントを決定（Training setと重複しない）
    for target_ep in validation_episode_candidates:
        rounded_down = (target_ep // checkpoint_interval) * checkpoint_interval
        rounded_up = rounded_down + checkpoint_interval

        candidates = []
        if rounded_down > 0 and rounded_down not in training_checkpoint_episodes:
            candidates.append((rounded_down, abs(target_ep - rounded_down)))
        if (
            rounded_up <= num_episodes
            and rounded_up not in training_checkpoint_episodes
        ):
            candidates.append((rounded_up, abs(target_ep - rounded_up)))

        if candidates:
            best_ep = min(candidates, key=lambda x: x[1])[0]
            validation_checkpoint_episodes.append(best_ep)
        elif rounded_down > 0:
            if abs(target_ep - rounded_down) <= abs(target_ep - rounded_up):
                validation_checkpoint_episodes.append(rounded_down)
            else:
                validation_checkpoint_episodes.append(
                    rounded_up if rounded_up <= num_episodes else rounded_down
                )

    # Test set用のチェックポイントを決定（Training setとValidation setと重複しない）
    used_episodes = training_checkpoint_episodes | set(validation_checkpoint_episodes)
    for target_ep in test_episode_candidates:
        rounded_down = (target_ep // checkpoint_interval) * checkpoint_interval
        rounded_up = rounded_down + checkpoint_interval

        candidates = []
        if rounded_down > 0 and rounded_down not in used_episodes:
            candidates.append((rounded_down, abs(target_ep - rounded_down)))
        if rounded_up <= num_episodes and rounded_up not in used_episodes:
            candidates.append((rounded_up, abs(target_ep - rounded_up)))

        if candidates:
            best_ep = min(candidates, key=lambda x: x[1])[0]
            test_checkpoint_episodes.append(best_ep)
        elif rounded_down > 0:
            if abs(target_ep - rounded_down) <= abs(target_ep - rounded_up):
                test_checkpoint_episodes.append(rounded_down)
            else:
                test_checkpoint_episodes.append(
                    rounded_up if rounded_up <= num_episodes else rounded_down
                )

    validation_checkpoint_episodes = sorted(set(validation_checkpoint_episodes))
    test_checkpoint_episodes = sorted(set(test_checkpoint_episodes))
    print(
        f"[Seed {seed}] Validation set checkpoints will be saved at episodes: {validation_checkpoint_episodes}",
        flush=True,
    )
    print(
        f"[Seed {seed}] Test set checkpoints will be saved at episodes: {test_checkpoint_episodes}",
        flush=True,
    )

    # チェックポイント保存用のヘルパー関数
    def save_checkpoint_if_needed(ep_count: int, prev_ep_count: int) -> None:
        """
        前回のエピソード数から現在のエピソード数までの間で、
        保存すべきチェックポイントがあるか判定し、保存する。

        Args:
            ep_count: 現在のエピソード数
            prev_ep_count: 前回のエピソード数
        """
        # New regime: keep only the final checkpoint in-memory (disk saving is handled in main()).
        if ep_count < num_episodes:
            return
        if "final" not in checkpoints:
            checkpoints["final"] = {
                "state_dict": opp_policy.state_dict().copy(),
                "prey_state_dict": prey_policy.state_dict().copy(),
                "episode": int(num_episodes),
                "set_type": "final",
                "reward_weights": reward_weights.copy(),
            }
        return

        if prev_ep_count >= num_episodes:
            return

        # 前回から現在までの範囲で、保存すべきチェックポイントを探す
        # 前回のエピソード数より大きく、現在のエピソード数以下の範囲で、
        # checkpoint_intervalの倍数をすべてチェック

        # 最初のチェックポイントエピソードを計算（前回より大きく、checkpoint_intervalの倍数）
        if prev_ep_count % checkpoint_interval == 0 and prev_ep_count > 0:
            # 前回がちょうど倍数だった場合、次の倍数から
            first_checkpoint = prev_ep_count + checkpoint_interval
        else:
            # 前回が倍数でない場合、次の倍数を計算
            first_checkpoint = (
                (prev_ep_count // checkpoint_interval) + 1
            ) * checkpoint_interval

        # デバッグ: チェックポイント範囲を表示（重要なチェックポイント付近で詳細ログ）
        debug_threshold = checkpoint_interval * 2  # チェックポイント間隔の2倍まで
        if ep_count <= debug_threshold or (
            ep_count % checkpoint_interval < num_workers * episodes_per_worker
        ):
            print(
                f"[Seed {seed}] [DEBUG] save_checkpoint_if_needed: ep_count={ep_count}, "
                f"prev={prev_ep_count}, first_checkpoint={first_checkpoint}",
                flush=True,
            )

        # 現在のエピソード数以下の範囲で、すべてのcheckpoint_intervalの倍数をチェック
        current_checkpoint = first_checkpoint
        while current_checkpoint <= ep_count and current_checkpoint <= num_episodes:
            ckpt_idx = current_checkpoint // checkpoint_interval

            # Training set用のチェックポイント（Validation setとTest setと重複しない場合のみ）
            used_episodes = set(validation_checkpoint_episodes) | set(
                test_checkpoint_episodes
            )
            if 1 <= ckpt_idx <= training_checkpoints_per_seed:
                if (
                    current_checkpoint not in used_episodes
                ):  # Validation/Test setと重複しない場合のみ
                    if ckpt_idx not in checkpoints:  # 重複保存を防ぐ
                        checkpoints[ckpt_idx] = {
                            "state_dict": opp_policy.state_dict().copy(),
                            "episode": current_checkpoint,
                            "set_type": "training",
                            "reward_weights": reward_weights.copy(),
                        }
                        print(
                            f"[Seed {seed}] ✓ Saved checkpoint {ckpt_idx} (episode {current_checkpoint}) -> training set",
                            flush=True,
                        )

            # 次のチェックポイントへ
            current_checkpoint += checkpoint_interval

        # Validation set用のチェックポイント（1/6, 2/6, 3/6地点）
        for val_episode in validation_checkpoint_episodes:
            if prev_ep_count < val_episode <= ep_count:
                val_idx = validation_checkpoint_episodes.index(val_episode)
                val_ckpt_key = f"validation_{val_idx}"

                if val_ckpt_key not in checkpoints:
                    checkpoints[val_ckpt_key] = {
                        "state_dict": opp_policy.state_dict().copy(),
                        "episode": val_episode,
                        "set_type": "validation",
                        "validation_index": val_idx,
                        "reward_weights": reward_weights.copy(),
                    }
                    target_eps = [
                        int(num_episodes / 6),
                        int(num_episodes * 2 / 6),
                        int(num_episodes * 3 / 6),
                    ]
                    target_label = ["1/6", "2/6", "3/6"][val_idx]
                    print(
                        f"[Seed {seed}] ✓ Saved validation checkpoint {val_idx} (episode {val_episode}, target={target_label}={target_eps[val_idx]}) -> validation set",
                        flush=True,
                    )

        # Test set用のチェックポイント（4/6, 5/6, 6/6地点）
        for test_episode in test_checkpoint_episodes:
            if prev_ep_count < test_episode <= ep_count:
                test_idx = test_checkpoint_episodes.index(test_episode)
                test_ckpt_key = f"test_{test_idx}"

                if test_ckpt_key not in checkpoints:
                    checkpoints[test_ckpt_key] = {
                        "state_dict": opp_policy.state_dict().copy(),
                        "episode": test_episode,
                        "set_type": "test",
                        "test_index": test_idx,
                        "reward_weights": reward_weights.copy(),
                    }
                    target_eps = [
                        int(num_episodes * 4 / 6),
                        int(num_episodes * 5 / 6),
                        num_episodes,
                    ]
                    target_label = ["4/6", "5/6", "6/6"][test_idx]
                    print(
                        f"[Seed {seed}] ✓ Saved test checkpoint {test_idx} (episode {test_episode}, target={target_label}={target_eps[test_idx]}) -> test set",
                        flush=True,
                    )

    for it in range(1, num_iterations + 1):
        # パラメータを各ワーカーに配布
        opp_sd_cpu = {k: v.cpu() for k, v in opp_policy.state_dict().items()}
        prey_sd_cpu = {k: v.cpu() for k, v in prey_policy.state_dict().items()}
        msg = {
            "cmd": "run",
            "opponent_policy": opp_sd_cpu,
            "prey_policy": prey_sd_cpu,
        }
        for q in param_queues:
            q.put(msg)

        # ワーカーからデータを収集
        iter_states = []
        iter_actions = []
        iter_logps = []
        iter_rewards = []
        iter_dones = []
        iter_prey_states = []
        iter_prey_actions = []
        iter_prey_logps = []
        iter_prey_rewards = []
        iter_prey_dones = []

        for wid in range(num_workers):
            worker_episodes = data_queues[wid].get()
            for ep in worker_episodes:
                iter_states.extend(list(ep["states"]))
                iter_actions.extend(list(ep["actions"]))
                iter_logps.extend(list(ep["logps"]))
                iter_rewards.extend(list(ep["rewards"]))
                iter_dones.extend(list(ep["dones"]))
                episode_returns.append(ep["return"])
                iter_prey_states.extend(list(ep["states"]))
                iter_prey_actions.extend(list(ep["prey"]["actions"]))
                iter_prey_logps.extend(list(ep["prey"]["logps"]))
                iter_prey_rewards.extend(list(ep["prey"]["rewards"]))
                iter_prey_dones.extend(list(ep["dones"]))
                prey_episode_returns.append(ep["prey"]["return"])
                episode_count += 1

        # PPO update (opponent)
        if len(iter_states) > 0:
            obs = torch.tensor(
                np.array(iter_states), dtype=torch.float32, device=device
            )
            actions = torch.tensor(
                np.array(iter_actions), dtype=torch.long, device=device
            )
            logps_old = torch.tensor(
                np.array(iter_logps), dtype=torch.float32, device=device
            )
            rewards = torch.tensor(
                np.array(iter_rewards), dtype=torch.float32, device=device
            )
            dones = torch.tensor(
                np.array(iter_dones), dtype=torch.float32, device=device
            )

            batch = {
                "obs": obs,
                "actions": actions,
                "logp_old": logps_old,
                "rewards": rewards,
                "dones": dones,
            }
            opp_ppo.update(opp_policy, opp_policy_opt, batch)

        # PPO update (prey π(a|s))
        if len(iter_prey_states) > 0:
            obs_p = torch.tensor(
                np.array(iter_prey_states), dtype=torch.float32, device=device
            )
            actions_p = torch.tensor(
                np.array(iter_prey_actions), dtype=torch.long, device=device
            )
            logps_old_p = torch.tensor(
                np.array(iter_prey_logps), dtype=torch.float32, device=device
            )
            rewards_p = torch.tensor(
                np.array(iter_prey_rewards), dtype=torch.float32, device=device
            )
            dones_p = torch.tensor(
                np.array(iter_prey_dones), dtype=torch.float32, device=device
            )
            batch_p = {
                "obs": obs_p,
                "actions": actions_p,
                "logp_old": logps_old_p,
                "rewards": rewards_p,
                "dones": dones_p,
            }
            prey_ppo.update(prey_policy, prey_policy_opt, batch_p)

        # Progress logging for first 100 episodes (every 10 iterations if episodes are small)
        if (
            episode_count <= 100
            and it % max(1, 10 // (num_workers * episodes_per_worker)) == 0
        ):
            avg_ret = (
                np.mean(episode_returns[-10:])
                if len(episode_returns) >= 10
                else np.mean(episode_returns)
            )
            print(
                f"[Seed {seed}] Episode {episode_count}/100 | "
                f"Avg return (last 10): {avg_ret:.3f}",
                flush=True,
            )

        # Progress logging every 1000 episodes
        if (
            episode_count % 1000 < num_workers * episodes_per_worker
            or episode_count >= num_episodes - num_workers * episodes_per_worker
        ):
            if episode_count > 0:
                avg_ret = (
                    np.mean(episode_returns[-100:])
                    if len(episode_returns) >= 100
                    else np.mean(episode_returns)
                )
                progress = 100.0 * episode_count / num_episodes
                elapsed_seed = time.time() - start_time_seed
                eta_seed = (
                    (elapsed_seed / episode_count) * (num_episodes - episode_count)
                    if episode_count > 0
                    else 0
                )
                print(
                    f"[Seed {seed}] Episode {episode_count}/{num_episodes} ({progress:.1f}%) | "
                    f"Avg return (last 100): {avg_ret:.3f} | "
                    f"Elapsed: {elapsed_seed/3600:.2f}h | ETA: {eta_seed/3600:.2f}h",
                    flush=True,
                )

        # チェックポイント保存判定（前回から現在までの範囲で保存すべきチェックポイントを探す）
        # デバッグ用: エピソード数とチェックポイント判定を表示
        if (
            episode_count % checkpoint_interval < num_workers * episodes_per_worker
            or episode_count >= num_episodes - num_workers * episodes_per_worker
        ):
            print(
                f"[Seed {seed}] [DEBUG] Episode {episode_count}, prev={prev_episode_count}, "
                f"ckpt_idx={episode_count // checkpoint_interval}, "
                f"should_save={episode_count % checkpoint_interval == 0}",
                flush=True,
            )

        save_checkpoint_if_needed(episode_count, prev_episode_count)
        prev_episode_count = episode_count

        if episode_count >= num_episodes:
            break

    # ループ終了後、最後のチェックポイントを確実に保存
    # （episode_countがnum_episodesを超えている場合でも、最後のチェックポイントを保存）
    if episode_count >= num_episodes:
        print(
            f"[Seed {seed}] [DEBUG] Final episode_count: {episode_count}, saving final checkpoints...",
            flush=True,
        )
        save_checkpoint_if_needed(num_episodes, prev_episode_count)

    print(
        f"[Seed {seed}] [DEBUG] Total checkpoints collected: {len(checkpoints)}",
        flush=True,
    )
    for ckpt_key in sorted(
        checkpoints.keys(), key=lambda x: (0 if isinstance(x, int) else 1, x)
    ):
        ckpt_data = checkpoints[ckpt_key]
        print(
            f"[Seed {seed}] [DEBUG]   - {ckpt_key}: episode {ckpt_data['episode']}, type={ckpt_data['set_type']}",
            flush=True,
        )

    # ワーカーを終了
    for q in param_queues:
        q.put({"cmd": "exit"})
    for p in workers:
        p.join()

    elapsed_seed = time.time() - start_time_seed
    avg_ret_final = np.mean(episode_returns) if episode_returns else 0.0
    print(
        f"\n[Seed {seed}] Training completed! "
        f"Episodes: {episode_count}, "
        f"Avg return: {avg_ret_final:.3f}, "
        f"Time: {elapsed_seed/3600:.2f}h, "
        f"Final checkpoint prepared",
        flush=True,
    )

    return checkpoints


def main():
    parser = argparse.ArgumentParser(
        description="Create fixed opponent set (10 total): 8 training + 2 test (multi-process)."
    )
    parser.add_argument(
        "--num_seeds", type=int, default=10, help="Number of independent PPO runs"
    )
    parser.add_argument(
        "--episodes_per_seed", type=int, default=50000, help="Episodes per seed"
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=2500,
        help="Save checkpoint every N episodes",
    )
    parser.add_argument(
        "--training_checkpoints_per_seed",
        type=int,
        default=20,
        help="Training checkpoints per seed",
    )
    parser.add_argument(
        "--validation_checkpoints_per_seed",
        type=int,
        default=3,
        help="Validation checkpoints per seed",
    )
    parser.add_argument(
        "--test_checkpoints_per_seed",
        type=int,
        default=3,
        help="Test checkpoints per seed",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent / "checkpoints" / "pretraining"
        ),
        help="Output root directory (will create pretraining/{fixed_opponents,simple_ppo_prey}/...)",
    )
    # マルチプロセス設定
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument(
        "--episodes_per_worker",
        type=int,
        default=4,
        help="Episodes per worker per iteration",
    )

    args = parser.parse_args()

    # Output layout:
    #   <output_dir>/
    #     fixed_opponents/{training,validation,test}/
    #     simple_ppo_prey/{training,validation,test}/
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    opp_root = output_root / "fixed_opponents"
    prey_root = output_root / "simple_ppo_prey"

    opp_training_dir = opp_root / "training"
    opp_validation_dir = opp_root / "validation"
    opp_test_dir = opp_root / "test"
    prey_training_dir = prey_root / "training"
    prey_validation_dir = prey_root / "validation"
    prey_test_dir = prey_root / "test"

    for d in (
        opp_training_dir,
        opp_validation_dir,
        opp_test_dir,
        prey_training_dir,
        prey_validation_dir,
        prey_test_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # New regime: we will save exactly 10 final opponents: 8 train + 2 test.
    total_training = 0
    total_validation = 0
    total_test = 0

    start_time = time.time()

    print("\n" + "=" * 70)
    print("Fixed Opponent Set Creation with Reward Randomization (RPG)")
    print("Multi-Process Implementation")
    print("=" * 70)
    print(f"Configuration:")
    print(f"  - Number of seeds: {args.num_seeds}")
    print(f"  - Episodes per seed: {args.episodes_per_seed:,}")
    print(f"  - Number of workers: {args.num_workers}")
    print(f"  - Episodes per worker per iteration: {args.episodes_per_worker}")
    print(f"  - Checkpoint interval: every {args.checkpoint_interval:,} episodes")
    print("  - Note: per-seed intermediate checkpoint saving is deprecated (final only on disk).")

    print(f"\n  ✓ Checkpoint distribution:")
    print("    - Saving ONLY the final opponent per seed (10 total).")
    print("    - Split: training seeds 0..7, test seeds 8..9. (validation empty)\n")

    print(f"  - Output directory: {output_root}")
    print(f"    - fixed_opponents: {opp_root}")
    print(f"    - simple_ppo_prey: {prey_root}")
    print(f"  - Device: {args.device}")
    print("=" * 70 + "\n")

    for seed in range(args.num_seeds):
        print(f"\n{'='*70}")
        print(
            f"Seed {seed+1}/{args.num_seeds} ({100.0 * seed / args.num_seeds:.1f}% overall)"
        )
        print(f"{'='*70}")

        # Estimate remaining time based on previous seeds
        if seed > 0:
            avg_time_per_seed = (time.time() - start_time) / seed
            remaining_seeds = args.num_seeds - seed
            estimated_remaining = avg_time_per_seed * remaining_seeds
            elapsed_total = time.time() - start_time
            print(
                f"[Overall Progress] Elapsed: {elapsed_total/3600:.2f}h | "
                f"ETA: {estimated_remaining/3600:.2f}h ({remaining_seeds} seeds remaining)",
                flush=True,
            )

        seed_start_time = time.time()

        # Reward Randomization (RPG): 各seedで異なるリワード重みをサンプリング
        reward_weights = sample_reward_weights(seed=seed)
        print(
            f"[Seed {seed}] Reward Randomization weights: {reward_weights}", flush=True
        )

        checkpoints = train_opponent_policy_mp(
            seed=seed,
            num_episodes=args.episodes_per_seed,
            checkpoint_interval=args.checkpoint_interval,
            device=args.device,
            num_workers=args.num_workers,
            episodes_per_worker=args.episodes_per_worker,
            reward_weights=reward_weights,
            training_checkpoints_per_seed=args.training_checkpoints_per_seed,
            validation_checkpoints_per_seed=args.validation_checkpoints_per_seed,
            test_checkpoints_per_seed=args.test_checkpoints_per_seed,
        )

        # Save ONLY final checkpoint for this seed, and place it into train/test split.
        # (We select the checkpoint with the maximum episode number.)
        final_key, final_ckpt = max(
            checkpoints.items(), key=lambda kv: int(kv[1].get("episode", 0))
        )
        state_dict = final_ckpt["state_dict"]
        episode = int(final_ckpt.get("episode", args.episodes_per_seed))
        reward_weights = final_ckpt.get("reward_weights", {})

        if seed < 8:
            set_type = "training"
            out_dir = opp_training_dir
            out_idx = total_training
            total_training += 1
        else:
            set_type = "test"
            out_dir = opp_test_dir
            out_idx = total_test
            total_test += 1

        # Opponent (predator) final
        opp_filename = f"seed{seed}_final.pt"
        opp_filepath = out_dir / opp_filename
        torch.save(
            {
                "state_dict": state_dict,
                "seed": seed,
                "checkpoint_index": out_idx,
                "set_type": set_type,
                "episode": episode,
                "reward_weights": reward_weights,
                "source_ckpt_key": str(final_key),
            },
            opp_filepath,
        )

        # Prey (π(a|s)) final: save into parallel directory
        prey_state_dict = final_ckpt.get("prey_state_dict", None)
        if prey_state_dict is None:
            raise RuntimeError(
                f"[Seed {seed}] missing prey_state_dict in final checkpoint (source={final_key})"
            )
        prey_out_dir = prey_training_dir if seed < 8 else prey_test_dir
        prey_filepath = prey_out_dir / opp_filename
        torch.save(
            {
                "state_dict": prey_state_dict,
                "seed": seed,
                "checkpoint_index": out_idx,
                "set_type": set_type,
                "episode": episode,
                "source_ckpt_key": str(final_key),
                "policy_type": "PreyPolicyUnconditional",
            },
            prey_filepath,
        )

        print(
            f"[Seed {seed}] Saved FINAL -> {set_type}: opp={opp_filepath} prey={prey_filepath} "
            f"(episode={episode}, source={final_key})",
            flush=True,
        )

        # keep validation empty
        _ = opp_validation_dir
        _ = prey_validation_dir

        # End seed loop

        # (Old: saving many checkpoints per seed removed.)

        seed_elapsed = time.time() - seed_start_time
        print(
            f"[Seed {seed}] Saved 1 final checkpoint to disk "
            f"(took {seed_elapsed/60:.1f} minutes)",
            flush=True,
        )

        # Overall progress
        elapsed_total = time.time() - start_time
        avg_time_per_seed = elapsed_total / (seed + 1)
        remaining_seeds = args.num_seeds - (seed + 1)
        eta_total = avg_time_per_seed * remaining_seeds
        print(
            f"\n[Overall Progress] Seeds completed: {seed + 1}/{args.num_seeds} | "
            f"Total elapsed: {elapsed_total/3600:.2f}h | "
            f"ETA: {eta_total/3600:.2f}h",
            flush=True,
        )

    elapsed = time.time() - start_time

    print(f"\n{'='*70}")
    print(f"Fixed Opponent Set Creation Completed!")
    print(f"{'='*70}")
    print(f"Summary:")
    print(f"  - Training set: {total_training} opponents (expected: 8)")
    print(f"  - Validation set: {total_validation} opponents (expected: 0)")
    print(f"  - Test set: {total_test} opponents (expected: 2)")
    expected_total = 10
    print(
        f"  - Total checkpoints: {total_training + total_validation + total_test} (expected: {expected_total})"
    )
    print(f"  - Total time: {elapsed / 3600:.2f} hours ({elapsed:.0f} seconds)")
    print(f"  - Average time per seed: {elapsed / args.num_seeds / 3600:.2f} hours")
    print(f"  - Output directory: {output_root}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
