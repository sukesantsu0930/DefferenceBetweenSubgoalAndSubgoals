from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PPOConfig:
    # Match MBOM-style PPO hyperparameters as closely as possible.
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    learning_rate: float = 3e-4  # a_learning_rate / v_learning_rate
    train_iters: int = 4  # a_update_times / v_update_times
    target_kl: float = 0.01
    value_coef: float = 0.5
    entropy_coef: float = 0.01  # entcoeff


class PPOValueNet(nn.Module):
    """Simple value network V(s) used as baseline."""

    def __init__(self, state_dim: int, hidden_dims=(64, 32)):
        super().__init__()
        layers = []
        last = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.Tanh())
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class PPOTrainer:
    """
    Minimal PPO trainer skeleton.

    This class is intentionally simple and can be extended later.
    It assumes that the policy returns a CategoricalDist with `logits`.
    """

    def __init__(
        self, cfg: PPOConfig, value_net: PPOValueNet, optimizer: torch.optim.Optimizer
    ):
        self.cfg = cfg
        self.value_net = value_net
        self.optimizer = optimizer

    def _compute_advantages(
        self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute GAE-style advantages and returns, episode-wise.
        This is aligned with MBOM's PPO_Buffer logic:
            deltas = r_t + gamma * V_{t+1} - V_t
            advantage_t = discounted_cumsum(deltas, gamma * lambda)
            return_t    = discounted_cumsum(reward, gamma)
        """
        T = rewards.shape[0]
        adv = torch.zeros_like(rewards)
        lastgaelam = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                nonterminal = 0.0  # no bootstrap beyond last step
                next_value = 0.0
            else:
                # `dones[t]` indicates whether step t ended an episode.
                # Using dones[t] (not dones[t+1]) prevents leakage of advantages
                # across episode boundaries when multiple episodes are concatenated.
                nonterminal = 1.0 - dones[t]
                next_value = values[t + 1]

            delta = rewards[t] + self.cfg.gamma * next_value * nonterminal - values[t]
            lastgaelam = (
                delta + self.cfg.gamma * self.cfg.lam * nonterminal * lastgaelam
            )
            adv[t] = lastgaelam

        # MBOM uses reward-to-go as the critic target; we approximate it here via
        # discounted cumulative sums of rewards.
        returns = torch.zeros_like(rewards)
        running_ret = 0.0
        for t in reversed(range(T)):
            running_ret = rewards[t] + self.cfg.gamma * running_ret * (1.0 - dones[t])
            returns[t] = running_ret

        return adv, returns

    def update(
        self,
        policy: nn.Module,
        policy_optimizer: torch.optim.Optimizer,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        Perform one PPO update for a single policy.

        Expected keys in `batch`:
            'obs': [T, state_dim]
            'actions': [T,]
            'logp_old': [T,]
            'rewards': [T,]
            'dones': [T,]
        """
        obs = batch["obs"]
        actions = batch["actions"]
        logp_old = batch["logp_old"]
        rewards = batch["rewards"]
        dones = batch["dones"]

        # Basic NaN/Inf diagnostics on inputs
        if (
            torch.isnan(obs).any()
            or torch.isnan(actions.float()).any()
            or torch.isnan(logp_old).any()
            or torch.isnan(rewards).any()
            or torch.isnan(dones).any()
        ):
            print(
                "[PPO] NaNs detected in batch before update: "
                f"obs_nan={torch.isnan(obs).any().item()}, "
                f"actions_nan={torch.isnan(actions.float()).any().item()}, "
                f"logp_old_nan={torch.isnan(logp_old).any().item()}, "
                f"rewards_nan={torch.isnan(rewards).any().item()}, "
                f"dones_nan={torch.isnan(dones).any().item()}",
                flush=True,
            )
            return {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0}

        with torch.no_grad():
            values = self.value_net(obs)

        advantages, returns = self._compute_advantages(rewards, values, dones)
        # Normalize advantages with numerical safety
        adv_mean = advantages.mean()
        adv_std = advantages.std()
        if adv_std == 0 or torch.isnan(adv_std):
            advantages = advantages - adv_mean
        else:
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        for _ in range(self.cfg.train_iters):
            # Policy loss
            dist = policy(obs)
            # Guard against NaNs/Infs in policy logits to aid debugging
            if torch.isnan(dist.logits).any() or torch.isinf(dist.logits).any():
                print(
                    "[PPO] Invalid logits detected during update; "
                    f"logits_nan={torch.isnan(dist.logits).any().item()}, "
                    f"logits_inf={torch.isinf(dist.logits).any().item()}, "
                    f"logits_min={float(torch.nan_to_num(dist.logits).min().item())}, "
                    f"logits_max={float(torch.nan_to_num(dist.logits).max().item())}",
                    flush=True,
                )
                return {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0}
            logp = dist.log_prob(actions)
            ratio = torch.exp(logp - logp_old)
            clip_adv = (
                torch.clamp(ratio, 1 - self.cfg.clip_ratio, 1 + self.cfg.clip_ratio)
                * advantages
            )
            loss_pi = -(torch.min(ratio * advantages, clip_adv)).mean()

            # Value loss
            value_pred = self.value_net(obs)
            loss_v = F.mse_loss(value_pred, returns)

            # Entropy bonus
            entropy = dist.entropy().mean()
            loss = (
                loss_pi + self.cfg.value_coef * loss_v - self.cfg.entropy_coef * entropy
            )

            policy_optimizer.zero_grad()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(policy.parameters()) + list(self.value_net.parameters()), 0.5
            )
            policy_optimizer.step()
            self.optimizer.step()

        return {
            "loss_pi": float(loss_pi.item()),
            "loss_v": float(loss_v.item()),
            "entropy": float(entropy.item()),
        }
