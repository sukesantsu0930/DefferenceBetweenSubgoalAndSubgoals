from dataclasses import dataclass

import torch
import torch.nn as nn

from .policy import mlp


@dataclass
class DynamicsOutput:
    s_next_pred: torch.Tensor


class DynamicsModel(nn.Module):
    """
    Dynamics model Γ_ζ(s, a^self, a^opp) -> s'.

    Trained with:
        L_dyn(ζ) = E[ 1/2 || s' − Γ_ζ(s,a^self,a^opp) ||^2 ]
    """

    def __init__(
        self,
        state_dim: int,
        self_action_dim: int,
        opp_action_dim: int,
        hidden_dims=(64, 32),
    ):
        super().__init__()
        input_dim = state_dim + self_action_dim + opp_action_dim
        self.net = mlp(input_dim, state_dim, hidden_dims=hidden_dims)

    def forward(
        self, s: torch.Tensor, a_self: torch.Tensor, a_opp: torch.Tensor
    ) -> DynamicsOutput:
        # Assume one-hot or embedded actions already; framework-level
        x = torch.cat([s, a_self, a_opp], dim=-1)
        s_next_pred = self.net(x)
        return DynamicsOutput(s_next_pred=s_next_pred)
