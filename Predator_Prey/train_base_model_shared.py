"""
共通ベースモデル学習スクリプト
単峰・多峰モードで共通のベースモデルを45,000エピソード学習（c=0のみ、GoalInferenceなし）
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
from tsom.algorithms.ppo import PPOConfig, PPOTrainer, PPOValueNet
from tsom.buffer.replay_buffer import ReplayBuffer
from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import (
    OpponentPolicy,
    OpponentPolicyModel,
    PreyPolicy,
    select_action_and_log_prob,
)

# Common opponent loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.learning_curve import (
    save_learning_curve_plots,
    write_hparams_txt,
    write_learning_curve_csv,
)
from utils.opponent_loader import load_opponent_set


def rollout_worker(
    worker_id: int,
    args: argparse.Namespace,
    param_queue: mp.Queue,
    data_queue: mp.Queue,
) -> None:
    """
    Worker process for base model training (always uses c=0, no GoalInference).
    """
    device = torch.device("cpu")

    env = OpenAIMPEPredatorPreyEnv(max_steps=args.max_steps_per_episode)
    state_dim = env.n_state
    prey_action_dim = env.n_action_prey
    opp_action_dim = env.n_action_predator
    n_predators = env.n_predators

    # Local models
    prey_policy = PreyPolicy(
        state_dim=state_dim,
        action_dim=prey_action_dim,
        goal_dim=state_dim,
    ).to(device)

    opp_model = OpponentPolicyModel(
        state_dim=state_dim,
        action_dim=opp_action_dim,
        n_predators=n_predators,
    ).to(device)

    dynamics = DynamicsModel(
        state_dim=state_dim,
        self_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
    ).to(device)

    opponents: List[OpponentPolicy] = []
    rng = np.random.RandomState(seed=worker_id)

    while True:
        msg: Dict[str, Any] = param_queue.get()
        cmd = msg.get("cmd", None)
        if cmd == "exit":
            break

        if cmd != "run":
            continue

        # Load weights from parent
        prey_policy.load_state_dict(msg["prey_policy"])
        opp_model.load_state_dict(msg["opp_model"])
        dynamics.load_state_dict(msg["dynamics"])

        opp_sds: List[Dict[str, Any]] = msg["opponents"]
        if len(opponents) != len(opp_sds):
            opponents.clear()
            opponents.extend(
                [
                    OpponentPolicy(
                        state_dim=state_dim,
                        action_dim=opp_action_dim,
                        n_predators=n_predators,
                    ).to(device)
                    for _ in range(len(opp_sds))
                ]
            )
        for opp, sd in zip(opponents, opp_sds):
            opp.load_state_dict(sd)

        episodes_per_worker: int = msg.get("episodes_per_worker", 1)

        worker_episodes: List[Dict[str, Any]] = []

        for _ in range(episodes_per_worker):
            s = env.reset()
            done = False

            # Sample opponent index
            i = int(rng.randint(0, len(opponents)))
            opp_policy = opponents[i]

            # Episode data collection
            ep_prey_states: List[np.ndarray] = []
            ep_prey_actions: List[int] = []
            ep_prey_logps: List[float] = []
            ep_prey_rewards: List[float] = []
            ep_prey_dones: List[float] = []

            # Buffer data
            ep_states: List[np.ndarray] = []
            ep_a_self: List[int] = []
            ep_a_opp: List[int] = []
            ep_s_next: List[np.ndarray] = []
            ep_rewards: List[float] = []
            ep_dones: List[bool] = []
            ep_c: List[np.ndarray] = []  # Always c=0

            ep_ret_prey = 0.0
            ep_ret_opp = 0.0
            steps = 0

            while not done and steps < args.max_steps_per_episode:
                s_tensor = torch.tensor(
                    s, dtype=torch.float32, device=device
                ).unsqueeze(0)

                # Base model: always use c=0 (no GoalInference)
                c = np.zeros(state_dim, dtype=np.float32)
                c_tensor = torch.tensor(
                    c, dtype=torch.float32, device=device
                ).unsqueeze(0)
                prey_dist = prey_policy(s_tensor, c_tensor)
                a_self, logp_self = select_action_and_log_prob(prey_dist)

                a_self_int = int(a_self.item())
                a_self_logp = float(logp_self.item())

                # Opponent action
                opp_dist = opp_policy(s_tensor)
                a_opp, logp_opp = select_action_and_log_prob(opp_dist)
                a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

                # Environment step
                step_out = env.step(a_self_int, a_opp_vec)
                if isinstance(step_out, tuple) and len(step_out) == 5:
                    s_next, r_self, a_opp_observed, done, info = step_out
                elif isinstance(step_out, tuple) and len(step_out) == 4:
                    s_next, r_self, done, info = step_out
                    a_opp_observed = a_opp_vec
                else:
                    raise ValueError(
                        f"Unexpected env.step output length: {len(step_out)}"
                    )

                if isinstance(info, dict) and "r_opp" in info:
                    r_opp = float(info["r_opp"])
                else:
                    r_opp = -float(r_self)

                # Record data
                ep_prey_states.append(s)
                ep_prey_actions.append(a_self_int)
                ep_prey_logps.append(a_self_logp)
                ep_prey_rewards.append(float(r_self))
                ep_prey_dones.append(float(done))

                ep_states.append(s)
                ep_a_self.append(a_self_int)
                ep_a_opp.append(a_opp_observed)
                ep_s_next.append(s_next)
                ep_rewards.append(float(r_self))
                ep_dones.append(done)
                ep_c.append(c)

                s = s_next
                steps += 1
                ep_ret_prey += float(r_self)
                ep_ret_opp += float(r_opp)

            worker_episodes.append(
                {
                    "opponent_index": i,
                    "prey": {
                        "states": (
                            np.asarray(ep_prey_states, dtype=np.float32)
                            if ep_prey_states
                            else np.array([], dtype=np.float32).reshape(0, state_dim)
                        ),
                        "actions": np.asarray(ep_prey_actions, dtype=np.int64),
                        "logps": np.asarray(ep_prey_logps, dtype=np.float32),
                        "rewards": np.asarray(ep_prey_rewards, dtype=np.float32),
                        "dones": np.asarray(ep_prey_dones, dtype=np.float32),
                        "goals": np.asarray(ep_c, dtype=np.float32),  # Always c=0
                    },
                    "buffer_data": {
                        "states": np.asarray(ep_states, dtype=np.float32),
                        "a_self": np.asarray(ep_a_self, dtype=np.int64),
                        "a_opp": np.asarray(ep_a_opp, dtype=np.int64),
                        "s_next": np.asarray(ep_s_next, dtype=np.float32),
                        "rewards": np.asarray(ep_rewards, dtype=np.float32),
                        "dones": np.asarray(ep_dones, dtype=bool),
                        "c": np.asarray(ep_c, dtype=np.float32),
                    },
                    "returns": {
                        "prey": float(ep_ret_prey),
                        "opp": float(ep_ret_opp),
                    },
                }
            )

        data_queue.put(worker_episodes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="共通ベースモデル学習 (単峰・多峰モードで共通、45,000エピソード、c=0のみ)"
    )
    parser.add_argument("--device", type=str, default="cuda")
    # 45,000 episodes: 2813 * 4 * 4 = 45,008 ≈ 45,000
    parser.add_argument("--num_iterations", type=int, default=2813)
    parser.add_argument("--episodes_per_worker", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--opponent_set_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent / "checkpoints" / "fixed_opponents"
        ),
        help="Directory containing fixed opponent set",
    )
    parser.add_argument("--max_steps_per_episode", type=int, default=200)
    parser.add_argument("--buffer_capacity", type=int, default=5000)
    parser.add_argument("--env_model_batch_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log_every_episodes",
        type=int,
        default=None,
        help=(
            "Console/logging frequency (episodes). If set, overrides default "
            "(num_workers * episodes_per_worker)."
        ),
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent
            / "checkpoints"
            / "main_training"
            / "base_shared"
            / "latest"
        ),
        help="Directory to save checkpoints",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)

    if args.seed is not None and args.seed >= 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # Reference environment
    env_ref = OpenAIMPEPredatorPreyEnv(max_steps=args.max_steps_per_episode)
    state_dim = env_ref.n_state
    prey_action_dim = env_ref.n_action_prey
    opp_action_dim = env_ref.n_action_predator
    n_predators = env_ref.n_predators

    # Models: 共通ベースモデル（単峰・多峰で共有）
    prey_policy = PreyPolicy(
        state_dim=state_dim,
        action_dim=prey_action_dim,
        goal_dim=state_dim,
    )

    opp_model = OpponentPolicyModel(
        state_dim=state_dim,
        action_dim=opp_action_dim,
        n_predators=n_predators,
    )

    dynamics = DynamicsModel(
        state_dim=state_dim,
        self_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
    )

    # Load fixed opponents
    print(f"[Base Model] Loading fixed opponents from {args.opponent_set_dir}...")
    fixed_opponent_data = load_opponent_set(
        set_type="training",
        opponent_set_dir=args.opponent_set_dir,
        indices=None,
        device="cpu",
    )

    actual_num_opponents = len(fixed_opponent_data)
    if actual_num_opponents == 0:
        raise ValueError(
            f"No opponents found in {args.opponent_set_dir}/training. "
            f"Please ensure the opponent set has been created."
        )

    opponents: List[OpponentPolicy] = []
    for opp_data in fixed_opponent_data:
        opp_policy = OpponentPolicy(
            state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
        )
        opp_policy.load_state_dict(opp_data["state_dict"])
        opponents.append(opp_policy)

    print(f"[Base Model] Loaded {len(opponents)} fixed opponents from training set.")

    prey_policy.to(device)
    for opp in opponents:
        opp.to(device)
    opp_model.to(device)
    dynamics.to(device)

    # Replay buffer
    buffer = ReplayBuffer(capacity=args.buffer_capacity)

    # PPO setup
    ppo_cfg = PPOConfig()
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

    # Optimizers for opponent model and dynamics
    opp_model_opt = torch.optim.Adam(opp_model.parameters(), lr=1e-3)
    dynamics_opt = torch.optim.Adam(dynamics.parameters(), lr=1e-3)

    # Statistics
    episode_returns_prey: List[float] = []
    episode_returns_opp: List[float] = []
    opp_loss_sum = 0.0
    opp_loss_count = 0
    opp_acc_correct = 0
    opp_acc_total = 0
    dyn_loss_sum = 0.0
    dyn_loss_count = 0

    total_episodes_target = (
        args.num_iterations * args.episodes_per_worker * args.num_workers
    )
    start_time = time.time()
    # Logging schedule: align to one iteration worth of episodes by default
    default_log_every = int(args.num_workers) * int(args.episodes_per_worker)
    if default_log_every <= 0:
        default_log_every = 1
    if args.log_every_episodes is not None and args.log_every_episodes > 0:
        log_every_episodes = int(args.log_every_episodes)
    else:
        log_every_episodes = default_log_every
    next_log_episode = log_every_episodes
    checkpoint_interval = 5000
    last_checkpoint_episode = 0
    checkpoint_counter = 0

    # Learning curve file
    base_dir = os.path.dirname(os.path.abspath(args.ckpt_dir))
    os.makedirs(base_dir, exist_ok=True)
    learning_curve_file = os.path.join(base_dir, "learning_curve.csv")

    # --- Save run parameters (hparams) once per run ---
    hparams: Dict[str, Any] = dict(vars(args))
    hparams.update(
        {
            "derived_base_dir": base_dir,
            "derived_total_episodes_target": int(total_episodes_target),
            "notes": "base model shared (c=0 only; no GoalInference)",
        }
    )
    write_hparams_txt(base_dir, hparams, filename="hparams.txt")

    def _flush_learning_artifacts() -> None:
        if len(episode_returns_prey) == 0:
            return
        write_learning_curve_csv(
            base_dir, episode_returns_prey, window=100, filename="learning_curve.csv"
        )
        save_learning_curve_plots(
            base_dir, episode_returns_prey, window=100, prefix="learning_curve"
        )

    print(
        f"[Base Model] Starting training on device={device} | "
        f"num_iterations={args.num_iterations}, episodes_per_worker={args.episodes_per_worker}, "
        f"num_workers={args.num_workers}, total_episodes≈{total_episodes_target}",
        flush=True,
    )

    # Multiprocessing setup
    mp.set_start_method("spawn", force=True)
    param_queues: List[mp.Queue] = [
        mp.Queue(maxsize=1) for _ in range(args.num_workers)
    ]
    data_queues: List[mp.Queue] = [mp.Queue(maxsize=1) for _ in range(args.num_workers)]

    workers: List[mp.Process] = []
    for wid in range(args.num_workers):
        p = mp.Process(
            target=rollout_worker, args=(wid, args, param_queues[wid], data_queues[wid])
        )
        p.start()
        workers.append(p)

    episodes_done = 0

    for it in range(1, args.num_iterations + 1):
        if episodes_done >= total_episodes_target:
            print(
                f"[Base Model] Target episodes ({total_episodes_target}) reached. Stopping training.",
                flush=True,
            )
            break

        # Distribute parameters to workers
        prey_sd_cpu = {k: v.cpu() for k, v in prey_policy.state_dict().items()}
        opp_model_sd_cpu = {k: v.cpu() for k, v in opp_model.state_dict().items()}
        dynamics_sd_cpu = {k: v.cpu() for k, v in dynamics.state_dict().items()}
        opp_sds_cpu = [
            {k: v.cpu() for k, v in opp.state_dict().items()} for opp in opponents
        ]

        msg = {
            "cmd": "run",
            "prey_policy": prey_sd_cpu,
            "opp_model": opp_model_sd_cpu,
            "dynamics": dynamics_sd_cpu,
            "opponents": opp_sds_cpu,
            "episodes_per_worker": args.episodes_per_worker,
        }
        for q in param_queues:
            q.put(msg)

        # Collect data from workers
        iter_prey_states: List[np.ndarray] = []
        iter_prey_actions: List[int] = []
        iter_prey_logps: List[float] = []
        iter_prey_rewards: List[float] = []
        iter_prey_dones: List[float] = []
        iter_prey_goals: List[np.ndarray] = []

        episodes_for_logging: List[Dict[str, Any]] = []

        for wid in range(args.num_workers):
            worker_eps = data_queues[wid].get()
            for ep in worker_eps:
                episodes_for_logging.append(ep)
                m = int(ep["opponent_index"])
                buffer_data = ep["buffer_data"]
                prey_ep = ep["prey"]

                # Append to replay buffer
                states = buffer_data["states"]
                actions_self = buffer_data["a_self"]
                actions_opp = buffer_data["a_opp"]
                s_next = buffer_data["s_next"]
                rewards = buffer_data["rewards"]
                dones = buffer_data["dones"]
                c_arr = buffer_data["c"]

                for t in range(states.shape[0]):
                    s_t = states[t]
                    a_self_t = int(actions_self[t])
                    a_opp_t = actions_opp[t]
                    s_next_t = s_next[t]
                    r_t = float(rewards[t])
                    done_t = bool(dones[t])
                    c_t = c_arr[t]

                    buffer.add(
                        s=s_t,
                        a_self=np.array([a_self_t], dtype=np.int64),
                        a_opp=np.array(a_opp_t, dtype=np.int64),
                        s_next=s_next_t,
                        r=r_t,
                        done=done_t,
                        c_uni=c_t,  # Base model uses c=0
                        c_multi=c_t,
                    )

                # Aggregate for PPO
                if prey_ep["states"].shape[0] > 0:
                    iter_prey_states.extend(list(prey_ep["states"]))
                    iter_prey_actions.extend(list(prey_ep["actions"]))
                    iter_prey_logps.extend(list(prey_ep["logps"]))
                    iter_prey_rewards.extend(list(prey_ep["rewards"]))
                    iter_prey_dones.extend(list(prey_ep["dones"]))
                    iter_prey_goals.extend(list(prey_ep["goals"]))

                episode_returns_prey.append(float(ep["returns"]["prey"]))
                episode_returns_opp.append(float(ep["returns"]["opp"]))
                episodes_done += 1

        # PPO update
        if len(iter_prey_states) > 0:
            obs = torch.tensor(
                np.asarray(iter_prey_states, dtype=np.float32), device=device
            )
            act = torch.tensor(
                np.asarray(iter_prey_actions, dtype=np.int64),
                dtype=torch.long,
                device=device,
            )
            logp_old = torch.tensor(
                np.asarray(iter_prey_logps, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
            rew = torch.tensor(
                np.asarray(iter_prey_rewards, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
            done = torch.tensor(
                np.asarray(iter_prey_dones, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )

            # Base model always uses c=0; we still keep goals from workers for completeness
            # but we feed the policy with the corresponding c tensor to satisfy PreyPolicy(s,c).
            goals_tensor = torch.tensor(
                np.asarray(iter_prey_goals, dtype=np.float32), device=device
            )

            batch = {
                "obs": obs,
                "actions": act,
                "logp_old": logp_old,
                "rewards": rew,
                "dones": done,
            }

            class GoalPolicyWrapper(torch.nn.Module):
                def __init__(self, base_policy: PreyPolicy, goals_tensor: torch.Tensor):
                    super().__init__()
                    self.base_policy = base_policy
                    self.goals_tensor = goals_tensor

                def forward(self, obs: torch.Tensor):
                    return self.base_policy(obs, self.goals_tensor)

            policy_wrapper = GoalPolicyWrapper(prey_policy, goals_tensor)
            prey_ppo.update(policy_wrapper, prey_policy_opt, batch)

        # Supervised updates for opponent model and dynamics
        if len(buffer) >= args.env_model_batch_size:
            s_b, c_b, a_self_b, a_opp_b, s_next_b, r_b, done_b = buffer.sample(
                args.env_model_batch_size
            )

            obs = torch.tensor(s_b, dtype=torch.float32, device=device)
            actions_self = torch.tensor(
                a_self_b, dtype=torch.long, device=device
            ).squeeze(-1)
            actions_opp = torch.tensor(a_opp_b, dtype=torch.long, device=device)
            s_next_t = torch.tensor(s_next_b, dtype=torch.float32, device=device)

            # Opponent model
            dist_opp_model = opp_model(obs)
            logits_opp = dist_opp_model.logits.reshape(-1, opp_action_dim)
            tgt_opp = actions_opp.reshape(-1)
            loss_opp = torch.nn.functional.nll_loss(
                torch.nn.functional.log_softmax(logits_opp, dim=-1),
                tgt_opp,
            )
            with torch.no_grad():
                pred_opp = torch.argmax(logits_opp, dim=-1)
                opp_acc_correct += int((pred_opp == tgt_opp).sum().item())
                opp_acc_total += int(tgt_opp.numel())
            opp_model_opt.zero_grad()
            loss_opp.backward()
            opp_model_opt.step()
            opp_loss_sum += float(loss_opp.item())
            opp_loss_count += 1

            # Dynamics model
            a_self_oh = torch.nn.functional.one_hot(
                actions_self, num_classes=prey_action_dim
            ).float()
            a_opp_oh = torch.nn.functional.one_hot(
                actions_opp, num_classes=opp_action_dim
            ).float()
            dyn_out = dynamics(obs, a_self_oh, a_opp_oh)
            loss_dyn = 0.5 * torch.mean((dyn_out.s_next_pred - s_next_t) ** 2)
            dynamics_opt.zero_grad()
            loss_dyn.backward()
            dynamics_opt.step()
            dyn_loss_sum += float(loss_dyn.item())
            dyn_loss_count += 1

        # Logging
        if episodes_done >= next_log_episode:
            if len(episode_returns_prey) >= 100:
                avg_reward_prey_100 = float(np.mean(episode_returns_prey[-100:]))
                avg_reward_opp_100 = float(np.mean(episode_returns_opp[-100:]))
            else:
                avg_reward_prey_100 = (
                    float(np.mean(episode_returns_prey))
                    if episode_returns_prey
                    else 0.0
                )
                avg_reward_opp_100 = (
                    float(np.mean(episode_returns_opp)) if episode_returns_opp else 0.0
                )

            opp_nll_avg = (
                (opp_loss_sum / max(1, opp_loss_count)) if opp_loss_count > 0 else 0.0
            )
            # Note: loss_dyn is defined as 0.5 * MSE, so convert back to MSE for logging.
            dyn_mse_half = (
                (dyn_loss_sum / max(1, dyn_loss_count)) if dyn_loss_count > 0 else 0.0
            )
            dyn_mse_avg = 2.0 * float(dyn_mse_half)
            opp_acc = (
                (opp_acc_correct / max(1, opp_acc_total)) if opp_acc_total > 0 else 0.0
            )

            # Save to learning curve file
            _flush_learning_artifacts()

            progress_pct = (
                100.0 * episodes_done / total_episodes_target
                if total_episodes_target > 0
                else 0.0
            )
            elapsed_time = time.time() - start_time
            if episodes_done > 0:
                time_per_episode = elapsed_time / episodes_done
                remaining_episodes = total_episodes_target - episodes_done
                eta_seconds = time_per_episode * remaining_episodes
                eta_hours = eta_seconds / 3600.0
                eta_minutes = (eta_seconds % 3600) / 60.0
            else:
                eta_hours = 0.0
                eta_minutes = 0.0

            print(
                f"[Base Model] Episode {episodes_done}/{total_episodes_target} ({progress_pct:.1f}%) | "
                f"Prey (100ep avg): {avg_reward_prey_100:.3f} | "
                f"Predator (100ep avg): {avg_reward_opp_100:.3f} | "
                f"OppModel acc: {opp_acc*100:.1f}% | "
                f"OppModel NLL: {opp_nll_avg:.4f} | Dyn MSE: {dyn_mse_avg:.4f} | "
                f"ETA: {eta_hours:.1f}h {eta_minutes:.0f}m",
                flush=True,
            )
            # Reset supervised stats so the next log reflects the recent interval
            opp_loss_sum = 0.0
            opp_loss_count = 0
            opp_acc_correct = 0
            opp_acc_total = 0
            dyn_loss_sum = 0.0
            dyn_loss_count = 0
            next_log_episode += log_every_episodes

        # Save checkpoint
        if episodes_done - last_checkpoint_episode >= checkpoint_interval:
            checkpoint_counter += 1
            checkpoint_episode = checkpoint_interval * checkpoint_counter

            ckpt_dir_interval = os.path.join(
                os.path.dirname(os.path.abspath(args.ckpt_dir)),
                f"ep{checkpoint_episode}",
            )
            os.makedirs(ckpt_dir_interval, exist_ok=True)

            ckpt_interval = {
                "prey_policy": prey_policy.state_dict(),
                "opp_model": opp_model.state_dict(),
                "dynamics": dynamics.state_dict(),
                "config": {
                    "state_dim": state_dim,
                    "prey_action_dim": prey_action_dim,
                    "opp_action_dim": opp_action_dim,
                    "n_predators": n_predators,
                    "goal_dim": state_dim,
                    "num_opponents": len(opponents),
                    "opponent_set_dir": args.opponent_set_dir,
                    "num_iterations": args.num_iterations,
                    "num_workers": args.num_workers,
                    "episodes_per_worker": args.episodes_per_worker,
                    "num_episodes": checkpoint_episode,
                    "max_steps_per_episode": args.max_steps_per_episode,
                    "buffer_capacity": args.buffer_capacity,
                    "env_model_batch_size": args.env_model_batch_size,
                    "batch_size": args.batch_size,
                    "device": args.device,
                    "seed": args.seed,
                },
            }

            ckpt_path_interval = os.path.join(ckpt_dir_interval, "models.pt")
            torch.save(ckpt_interval, ckpt_path_interval)

            with open(
                os.path.join(ckpt_dir_interval, "buffer_size.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(f"{len(buffer)}\n")

            print(
                f"[Base Model] Checkpoint saved at episode {checkpoint_episode}: {ckpt_dir_interval}",
                flush=True,
            )
            last_checkpoint_episode = episodes_done

            # Also flush learning artifacts at checkpoint
            _flush_learning_artifacts()

    # Tell workers to exit
    for q in param_queues:
        q.put({"cmd": "exit"})
    for p in workers:
        p.join()

    # Training summary
    if episode_returns_prey:
        avg_prey = float(np.mean(episode_returns_prey))
        last_n = min(50, len(episode_returns_prey))
        avg_prey_last = float(np.mean(episode_returns_prey[-last_n:]))
        print(
            f"[Base Model/Summary] Prey return: avg={avg_prey:.3f}, "
            f"last{last_n}_avg={avg_prey_last:.3f}",
            flush=True,
        )

    if opp_loss_count > 0:
        print(
            f"[Base Model/Summary] Opponent model NLL: "
            f"avg_loss={opp_loss_sum / max(1, opp_loss_count):.4f} "
            f"(updates={opp_loss_count})",
            flush=True,
        )
    if dyn_loss_count > 0:
        print(
            f"[Base Model/Summary] Dynamics model MSE: "
            f"avg_loss={dyn_loss_sum / max(1, dyn_loss_count):.4f} "
            f"(updates={dyn_loss_count})",
            flush=True,
        )

    # Save final checkpoint
    final_episode = episodes_done
    base_dir = os.path.dirname(os.path.abspath(args.ckpt_dir))

    if final_episode > 0:
        ckpt_dir_final = os.path.join(base_dir, f"ep{final_episode}")
        os.makedirs(ckpt_dir_final, exist_ok=True)

        ckpt_final = {
            "prey_policy": prey_policy.state_dict(),
            "opp_model": opp_model.state_dict(),
            "dynamics": dynamics.state_dict(),
            "config": {
                "state_dim": state_dim,
                "prey_action_dim": prey_action_dim,
                "opp_action_dim": opp_action_dim,
                "n_predators": n_predators,
                "goal_dim": state_dim,
                "num_opponents": len(opponents),
                "opponent_set_dir": args.opponent_set_dir,
                "num_iterations": args.num_iterations,
                "num_workers": args.num_workers,
                "episodes_per_worker": args.episodes_per_worker,
                "num_episodes": final_episode,
                "max_steps_per_episode": args.max_steps_per_episode,
                "buffer_capacity": args.buffer_capacity,
                "env_model_batch_size": args.env_model_batch_size,
                "batch_size": args.batch_size,
                "device": args.device,
                "seed": args.seed,
            },
        }

        ckpt_path_final = os.path.join(ckpt_dir_final, "models.pt")
        torch.save(ckpt_final, ckpt_path_final)

        with open(
            os.path.join(ckpt_dir_final, "buffer_size.txt"), "w", encoding="utf-8"
        ) as f:
            f.write(f"{len(buffer)}\n")

        print(
            f"[Base Model] Final checkpoint saved at episode {final_episode}: {ckpt_dir_final}",
            flush=True,
        )

    # --- Save learning artifacts (final) ---
    _flush_learning_artifacts()


if __name__ == "__main__":
    main()
