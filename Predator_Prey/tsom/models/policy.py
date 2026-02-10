from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


def mlp(
    input_dim: int, output_dim: int, hidden_dims=(64, 32), activation=nn.Tanh
) -> nn.Sequential:
    layers = []
    last_dim = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(last_dim, h))
        layers.append(activation())
        last_dim = h
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


@dataclass
class CategoricalDist:
    logits: torch.Tensor  # shape [B, A] or [B, P, A] (multi-predator)

    def _dist(self) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.logits)

    def sample(self) -> torch.Tensor:
        dist = self._dist()
        return dist.sample()  # [B] or [B, P]

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        dist = self._dist()
        logp = dist.log_prob(actions)
        # If multi-predator, sum log-probs over predators to obtain joint logp
        if logp.dim() > 1:
            logp = logp.sum(dim=-1)
        return logp

    def entropy(self) -> torch.Tensor:
        dist = self._dist()
        ent = dist.entropy()
        # If multi-predator, sum entropies over predators
        if ent.dim() > 1:
            ent = ent.sum(dim=-1)
        return ent


class PreyPolicy(nn.Module):
    """
    Prey policy π_θ(a^self | s, c).

    Inputs:
        s: state tensor, shape [B, state_dim]
        c: target-state vector (in state space), shape [B, goal_dim] where goal_dim = state_dim
    """

    def __init__(
        self, state_dim: int, action_dim: int, goal_dim: int, hidden_dims=(64, 32)
    ):
        super().__init__()
        # Keep track of input split for (s, c)
        self.state_dim = state_dim
        self.goal_dim = goal_dim
        self.net = mlp(state_dim + goal_dim, action_dim, hidden_dims=hidden_dims)

    def forward(self, s: torch.Tensor, c: Optional[torch.Tensor]) -> CategoricalDist:
        if c is None:
            raise ValueError(
                "PreyPolicy requires target-state/context input c (use zero vector if not available)."
            )
        x = torch.cat([s, c], dim=-1)
        logits = self.net(x)
        return CategoricalDist(logits=logits)


class PreyPolicyUnconditional(nn.Module):
    """
    Unconditional prey policy π(a^self | s).

    This is used to train/evaluate π(a|s) separately from π(a|s,c=0),
    to validate whether the warmup policy with c=0 behaves as a true
    "no-information baseline".
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims=(64, 32)):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net = mlp(state_dim, action_dim, hidden_dims=hidden_dims)

    def forward(self, s: torch.Tensor) -> CategoricalDist:
        logits = self.net(s)
        return CategoricalDist(logits=logits)


class PreyPolicyConditional(nn.Module):
    """
    Prey policy π_θ_cond(a^self | s, a^opp) - opponent action conditioned policy.

    Inputs:
        s: state tensor, shape [B, state_dim]
        a_opp: opponent action, shape [B] (int indices) for single predator,
               or [B, n_predators] (int indices) / [B, n_predators, opp_action_dim] (one-hot)
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        opp_action_dim: int,
        n_predators: int = 1,
        hidden_dims=(64, 32),
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.opp_action_dim = opp_action_dim
        self.n_predators = n_predators
        # Input is (s, one-hot(a_opp) flattened across predators)
        self.net = mlp(
            state_dim + opp_action_dim * n_predators,
            action_dim,
            hidden_dims=hidden_dims,
        )

    def forward(self, s: torch.Tensor, a_opp: torch.Tensor) -> CategoricalDist:
        """
        Args:
            s: state tensor, shape [B, state_dim]
            a_opp: opponent action, shape [B] or [B, n_predators] (int),
                   or one-hot [B, n_predators, opp_action_dim]
        """
        if a_opp.dim() == 1:
            a_opp_indices = a_opp.long().unsqueeze(-1)  # [B,1]
        elif a_opp.dim() == 2 and a_opp.shape[-1] == 1:
            a_opp_indices = a_opp.long()  # [B,1]
        elif a_opp.dim() == 2:  # [B, P] indices
            a_opp_indices = a_opp.long()
        elif a_opp.dim() == 3 and a_opp.shape[-1] == self.opp_action_dim:
            # already one-hot [B, P, A]
            a_opp_onehot = a_opp.float()
            if a_opp_onehot.shape[1] != self.n_predators:
                raise ValueError(
                    f"a_opp one-hot P mismatch: expected {self.n_predators}, got {a_opp_onehot.shape[1]}"
                )
            a_opp_flat = a_opp_onehot.reshape(a_opp_onehot.shape[0], -1)
            x = torch.cat([s, a_opp_flat], dim=-1)
            logits = self.net(x)
            return CategoricalDist(logits=logits)
        else:
            raise ValueError(f"Unsupported a_opp shape {a_opp.shape}")

        # one-hot per predator then flatten
        if a_opp_indices.shape[1] == 1 and self.n_predators > 1:
            # broadcast same action to all predators
            a_opp_indices = a_opp_indices.expand(-1, self.n_predators)
        a_opp_onehot = torch.nn.functional.one_hot(
            a_opp_indices.clamp(min=0), num_classes=self.opp_action_dim
        ).float()  # [B, P, A]
        if a_opp_onehot.shape[1] != self.n_predators:
            raise ValueError(
                f"a_opp P mismatch: expected {self.n_predators}, got {a_opp_onehot.shape[1]}"
            )
        a_opp_flat = a_opp_onehot.reshape(a_opp_onehot.shape[0], -1)

        x = torch.cat([s, a_opp_flat], dim=-1)
        logits = self.net(x)
        return CategoricalDist(logits=logits)


class OpponentPolicy(nn.Module):
    """
    One of the ν opponent policies π^{(i)}(a^opp | s).

    Supports multiple predators by sampling an action per predator independently
    from the same state-conditioned logits (factorized joint).
    Used only in Phase 1 for co-training; in Phase 2 they are fixed.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_predators: int = 1,
        hidden_dims=(64, 32),
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_predators = n_predators
        self.net = mlp(state_dim, action_dim, hidden_dims=hidden_dims)

    def forward(self, s: torch.Tensor) -> CategoricalDist:
        logits_single = self.net(s)  # [B, A]
        if self.n_predators > 1:
            logits = logits_single.unsqueeze(1).expand(
                -1, self.n_predators, -1
            )  # [B, P, A]
        else:
            logits = logits_single
        return CategoricalDist(logits=logits)


class OpponentPolicyModel(nn.Module):
    """
    Opponent policy model π_φ^{opp}(a^opp | s).

    Trained with:
        L_opp(φ) = E_{(s,a^opp)∼D}[ − log π_φ^{opp}(a^opp|s) ]
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_predators: int = 1,
        hidden_dims=(64, 32),
    ):
        super().__init__()
        self.n_predators = n_predators
        self.net = mlp(state_dim, action_dim, hidden_dims=hidden_dims)

    def forward(self, s: torch.Tensor) -> CategoricalDist:
        logits_single = self.net(s)
        if self.n_predators > 1:
            logits = logits_single.unsqueeze(1).expand(-1, self.n_predators, -1)
        else:
            logits = logits_single
        return CategoricalDist(logits=logits)


def select_action_and_log_prob(
    dist: CategoricalDist,
) -> Tuple[torch.Tensor, torch.Tensor]:
    a = dist.sample()
    logp = dist.log_prob(a)
    return a, logp
