"""
Phase 1: Pretraining (Algorithm 1 in architecture.txt) for TSOM.

This module wires together:
    - Prey policy π_θ
    - ν opponent policies {π^{(i)}}
    - Opponent policy model π_φ^{opp}
    - Dynamics model Γ_ζ
    - AutoEncoder (φ_α, ψ_β)
    - Replay buffer D
and performs environment interaction + periodic updates.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from torch import optim
from tsom.algorithms.ppo import PPOConfig, PPOTrainer, PPOValueNet
from tsom.buffer.replay_buffer import ReplayBuffer
from tsom.envs.predator_prey_env import PredatorPreyEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import (
    OpponentPolicy,
    OpponentPolicyModel,
    PreyPolicy,
    select_action_and_log_prob,
)


@dataclass
class PretrainConfig:
    """
    Phase 1 pretraining configuration.

    We follow the TSOM-style structure:
        - Prey and ν joint opponents are both trained with on-policy PPO.
        - A shared replay buffer D stores transitions for training
          opponent model and dynamics model.
    """

    num_episodes: int = 50_000
    buffer_capacity: int = 5000
    env_model_batch_size: int = 64
    # MBOM に倣い、複数エピソード分をまとめて 1 回 PPO 更新するためのバッチ単位
    episodes_per_iter: int = 4
    device: str = "cpu"


class PreyPolicyZeroGoal(torch.nn.Module):
    """
    Wrapper to use π_θ(s, c) during Phase 1 where c is absent.

    We feed a zero-vector for c so that the underlying network architecture
    (used later in Phase 2) can be reused without modification.
    """

    def __init__(self, base_policy: PreyPolicy):
        super().__init__()
        self.base_policy = base_policy
        self.state_dim = base_policy.state_dim
        self.goal_dim = base_policy.goal_dim

    def forward(self, s: torch.Tensor):
        batch_size = s.shape[0]
        device = s.device
        c = torch.zeros((batch_size, self.goal_dim), dtype=s.dtype, device=device)
        return self.base_policy(s, c)


def run_pretraining(
    env: PredatorPreyEnv,
    prey_policy: PreyPolicy,
    opponents: List[OpponentPolicy],
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    cfg: PretrainConfig,
) -> ReplayBuffer:
    """
    Phase 1: Pretraining

    - Opponents {π^{(i)}} are fixed (pretrained)
    - Each episode:
        * Sample an opponent index i ∼ Uniform({1,…,ν})
        * Run an episode where prey π_θ and fixed opponent π^{(i)} interact
        * Update prey with on-policy PPO
        * Store all transitions in replay buffer D
    - After each iteration:
        * Update opponent policy model π_φ^{opp}
        * Update dynamics model Γ_ζ
    """
    device = torch.device(cfg.device)
    print(
        f"[Phase1] Starting pretraining on device={device} | "
        f"num_episodes={cfg.num_episodes}, buffer_capacity={cfg.buffer_capacity}, "
        f"env_model_batch_size={cfg.env_model_batch_size}",
        flush=True,
    )
    prey_policy.to(device)
    for opp in opponents:
        opp.to(device)
    opp_model.to(device)
    dynamics.to(device)

    # Get action dimensions from environment
    prey_action_dim = env.n_action_prey
    opp_action_dim = env.n_action_predator
    n_predators = env.n_predators

    # Replay buffer for environment / opponent model / dynamics
    buffer = ReplayBuffer(capacity=cfg.buffer_capacity)

    # --- Statistics for post-hoc summary (MBOM-style rough diagnostics) ---
    episode_returns_prey: list[float] = []
    episode_returns_opp: list[float] = []
    opp_return_sum = [0.0 for _ in opponents]
    opp_return_count = [0 for _ in opponents]

    # Moving sums for supervised model losses
    opp_loss_sum = 0.0
    opp_loss_count = 0
    dyn_loss_sum = 0.0
    dyn_loss_count = 0

    # --- PPO setup: prey and ν opponents ---
    prey_policy_zero = PreyPolicyZeroGoal(prey_policy).to(device)
    state_dim = prey_policy_zero.state_dim

    ppo_cfg = PPOConfig()

    # Prey
    prey_value_net = PPOValueNet(state_dim=state_dim).to(device)
    prey_value_opt = optim.Adam(prey_value_net.parameters(), lr=ppo_cfg.learning_rate)
    prey_ppo = PPOTrainer(
        cfg=ppo_cfg, value_net=prey_value_net, optimizer=prey_value_opt
    )
    prey_policy_opt = optim.Adam(prey_policy.parameters(), lr=ppo_cfg.learning_rate)

    # Opponents are fixed (pretrained), so no PPO setup needed

    # --- Optimizers for opponent model, dynamics ---
    opp_model_opt = optim.Adam(opp_model.parameters(), lr=1e-3)
    dynamics_opt = optim.Adam(dynamics.parameters(), lr=1e-3)

    # --- MBOM-style: collect multiple episodes, then update PPO once per iteration ---
    total_episodes = cfg.num_episodes
    episodes_done = 0
    iter_idx = 0

    while episodes_done < total_episodes:
        iter_idx += 1

        # Aggregated on-policy data for this iteration
        iter_prey_states, iter_prey_actions, iter_prey_logps = [], [], []
        iter_prey_rewards, iter_prey_dones = [], []

        # For progress logging
        iter_steps = 0

        episodes_this_iter = 0
        while (
            episodes_this_iter < cfg.episodes_per_iter
            and episodes_done < total_episodes
        ):
            ep_index = episodes_done  # zero-based

            s = env.reset()
            done = False

            # Sample opponent index i for this episode
            i = np.random.randint(0, len(opponents))
            opp_policy = opponents[i]  # fixed (pretrained)

            # Per-episode stats
            ep_ret_prey = 0.0
            ep_ret_opp = 0.0
            ep_steps = 0

            while not done:
                s_tensor = torch.tensor(
                    s, dtype=torch.float32, device=device
                ).unsqueeze(0)

                # Prey action (uses zero goal during Phase 1)
                prey_dist = prey_policy_zero(s_tensor)
                a_self, logp_self = select_action_and_log_prob(prey_dist)

                # Opponent action (vector per predator)
                opp_dist = opp_policy(s_tensor)
                a_opp, logp_opp = select_action_and_log_prob(opp_dist)  # a_opp: [1, P]

                # Convert to Python types for env
                a_self_int = int(a_self.item())
                a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

                step_out = env.step(a_self_int, a_opp_vec)
                if isinstance(step_out, tuple) and len(step_out) == 5:
                    s_next, r_self, a_opp_taken, done, info = step_out
                elif isinstance(step_out, tuple) and len(step_out) == 4:
                    s_next, r_self, done, info = step_out
                    a_opp_taken = a_opp_vec
                else:
                    raise ValueError(
                        f"Unexpected env.step output length: {len(step_out)}"
                    )

                # Use MBOM-style opponent reward if available; otherwise fall back to zero-sum approx.
                if isinstance(info, dict) and "r_opp" in info:
                    r_opp = float(info["r_opp"])
                else:
                    r_opp = -float(r_self)

                # Store in replay buffer for model-based components
                buffer.add(
                    s=s,
                    a_self=np.array([a_self_int], dtype=np.int64),
                    a_opp=np.array(a_opp_taken, dtype=np.int64),
                    s_next=s_next,
                    r=float(r_self),
                    done=done,
                    c=None,
                )

                # Append to aggregated on-policy trajectories (prey)
                iter_prey_states.append(s)
                iter_prey_actions.append(a_self_int)
                iter_prey_logps.append(float(logp_self.item()))
                iter_prey_rewards.append(float(r_self))
                iter_prey_dones.append(float(done))

                s = s_next
                ep_steps += 1
                iter_steps += 1
                ep_ret_prey += float(r_self)
                ep_ret_opp += float(r_opp)

            # --- Per-episode statistics (MBOM-style) ---
            episode_returns_prey.append(ep_ret_prey)
            episode_returns_opp.append(ep_ret_opp)
            opp_return_sum[i] += ep_ret_opp
            opp_return_count[i] += 1

            episodes_done += 1
            episodes_this_iter += 1

            # Simple per-episode logging
            if (
                episodes_done <= 5
                or episodes_done % 10 == 0
                or episodes_done == total_episodes
            ):
                print(
                    f"[Phase1] Episode {episodes_done}/{total_episodes} "
                    f"| steps={ep_steps} "
                    f"| R_prey={ep_ret_prey:.3f} "
                    f"| R_opp={ep_ret_opp:.3f} "
                    f"| replay_size={len(buffer)}/{cfg.buffer_capacity}",
                    flush=True,
                )

        # --- PPO update for this iteration (prey) ---
        if len(iter_prey_states) > 0:
            prey_obs = torch.tensor(
                np.asarray(iter_prey_states, dtype=np.float32), device=device
            )
            prey_act = torch.tensor(iter_prey_actions, dtype=torch.long, device=device)
            prey_logp_old = torch.tensor(
                iter_prey_logps, dtype=torch.float32, device=device
            )
            prey_rew = torch.tensor(
                iter_prey_rewards, dtype=torch.float32, device=device
            )
            prey_done = torch.tensor(
                iter_prey_dones, dtype=torch.float32, device=device
            )

            prey_batch = {
                "obs": prey_obs,
                "actions": prey_act,
                "logp_old": prey_logp_old,
                "rewards": prey_rew,
                "dones": prey_done,
            }
            prey_ppo.update(prey_policy_zero, prey_policy_opt, prey_batch)

        # --- Supervised updates for opponent model, dynamics, AE ---
        if len(buffer) >= cfg.env_model_batch_size:
            s_b, _c_b, a_self_b, a_opp_b, s_next_b, r_b, done_b = buffer.sample(
                cfg.env_model_batch_size
            )

            obs = torch.tensor(s_b, dtype=torch.float32, device=device)
            actions_self = torch.tensor(
                a_self_b, dtype=torch.long, device=device
            ).squeeze(-1)
            actions_opp = torch.tensor(
                a_opp_b, dtype=torch.long, device=device
            )  # [B, P]
            s_next_t = torch.tensor(s_next_b, dtype=torch.float32, device=device)

            # Opponent policy model π_φ^{opp}
            dist_opp_model = opp_model(obs)  # logits [B,P,A]
            logits_opp = dist_opp_model.logits.reshape(-1, opp_action_dim)  # [B*P, A]
            tgt_opp = actions_opp.reshape(-1)  # [B*P]
            loss_opp = torch.nn.functional.nll_loss(
                torch.nn.functional.log_softmax(logits_opp, dim=-1),
                tgt_opp,
            )
            opp_model_opt.zero_grad()
            loss_opp.backward()
            opp_model_opt.step()
            opp_loss_sum += float(loss_opp.item())
            opp_loss_count += 1

            # Dynamics model Γ_ζ(s, a_self, a_opp)
            a_self_oh = torch.nn.functional.one_hot(
                actions_self, num_classes=prey_action_dim
            ).float()
            a_opp_oh = torch.nn.functional.one_hot(
                actions_opp, num_classes=opp_action_dim
            ).float()  # [B, P, A]
            dyn_out = dynamics(obs, a_self_oh, a_opp_oh)
            loss_dyn = 0.5 * torch.mean((dyn_out.s_next_pred - s_next_t) ** 2)
            dynamics_opt.zero_grad()
            loss_dyn.backward()
            dynamics_opt.step()
            dyn_loss_sum += float(loss_dyn.item())
            dyn_loss_count += 1

    # --- Rough summary diagnostics (similar spirit to MBOM pretraining script) ---
    if len(episode_returns_prey) > 0:
        avg_prey = float(np.mean(episode_returns_prey))
        last_n = min(50, len(episode_returns_prey))
        avg_prey_last = float(np.mean(episode_returns_prey[-last_n:]))
        print(
            f"[Phase1/Summary] Prey return: avg={avg_prey:.3f}, "
            f"last{last_n}_avg={avg_prey_last:.3f}",
            flush=True,
        )

    for idx in range(len(opponents)):
        if opp_return_count[idx] > 0:
            avg_ri = opp_return_sum[idx] / opp_return_count[idx]
            print(
                f"[Phase1/Summary] Opponent {idx}: "
                f"episodes={opp_return_count[idx]}, avg_return={avg_ri:.3f}",
                flush=True,
            )
        else:
            print(
                f"[Phase1/Summary] Opponent {idx}: episodes=0 (not sampled)",
                flush=True,
            )

    # Supervised model diagnostics
    if opp_loss_count > 0:
        print(
            f"[Phase1/Summary] Opponent model NLL: "
            f"avg_loss={opp_loss_sum / max(1, opp_loss_count):.4f} "
            f"(updates={opp_loss_count})",
            flush=True,
        )
    if dyn_loss_count > 0:
        print(
            f"[Phase1/Summary] Dynamics model MSE: "
            f"avg_loss={dyn_loss_sum / max(1, dyn_loss_count):.4f} "
            f"(updates={dyn_loss_count})",
            flush=True,
        )

    return buffer
