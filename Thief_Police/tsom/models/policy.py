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
    logits: torch.Tensor

    def sample(self) -> torch.Tensor:
        return torch.distributions.Categorical(logits=self.logits).sample()

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Categorical(logits=self.logits).log_prob(actions)

    def entropy(self) -> torch.Tensor:
        return torch.distributions.Categorical(logits=self.logits).entropy()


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


class OpponentPolicy(nn.Module):
    """
    One of the ν opponent policies π^{(i)}(a^opp | s).

    Used only in Phase 1 for co-training; in Phase 2 they are fixed.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims=(64, 32)):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net = mlp(state_dim, action_dim, hidden_dims=hidden_dims)

    def forward(self, s: torch.Tensor) -> CategoricalDist:
        logits = self.net(s)
        return CategoricalDist(logits=logits)


class OpponentPolicyModel(nn.Module):
    """
    Opponent policy model π_φ^{opp}(a^opp | s).

    Trained with:
        L_opp(φ) = E_{(s,a^opp)∼D}[ − log π_φ^{opp}(a^opp|s) ]
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims=(64, 32)):
        super().__init__()
        self.net = mlp(state_dim, action_dim, hidden_dims=hidden_dims)

    def forward(self, s: torch.Tensor) -> CategoricalDist:
        logits = self.net(s)
        return CategoricalDist(logits=logits)


def select_action_and_log_prob(
    dist: CategoricalDist,
) -> Tuple[torch.Tensor, torch.Tensor]:
    a = dist.sample()
    logp = dist.log_prob(a)
    return a, logp
