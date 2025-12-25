from dataclasses import dataclass

import torch
import torch.nn as nn

from .policy import mlp


@dataclass
class DynamicsOutput:
    s_next_pred: torch.Tensor


class DynamicsModel(nn.Module):
    """
    Dynamics model Γ_ζ(s, a^self, a^opp_vec) -> s'.

    Trained with:
        L_dyn(ζ) = E[ 1/2 || s' − Γ_ζ(s,a^self,a^opp_vec) ||^2 ]
    """

    def __init__(
        self,
        state_dim: int,
        self_action_dim: int,
        opp_action_dim: int,
        n_predators: int = 1,
        hidden_dims=(64, 32),
    ):
        super().__init__()
        self.state_dim = state_dim
        self.self_action_dim = self_action_dim
        self.opp_action_dim = opp_action_dim
        self.n_predators = n_predators
        input_dim = state_dim + self_action_dim + opp_action_dim * n_predators
        self.net = mlp(input_dim, state_dim, hidden_dims=hidden_dims)

    def forward(
        self, s: torch.Tensor, a_self: torch.Tensor, a_opp: torch.Tensor
    ) -> DynamicsOutput:
        # a_self: [B, A_self] one-hot
        # a_opp:  [B, P, A_opp] one-hot or [B, P] int -> convert
        if a_opp.dim() == 2:
            if a_opp.shape[1] == 1 and self.n_predators > 1:
                a_opp = a_opp.expand(-1, self.n_predators)
            a_opp = torch.nn.functional.one_hot(
                a_opp.long().clamp(min=0), num_classes=self.opp_action_dim
            ).float()
        if a_opp.dim() != 3:
            raise ValueError(f"a_opp must be [B, P, A_opp], got {a_opp.shape}")
        if a_opp.shape[1] != self.n_predators:
            raise ValueError(
                f"a_opp P mismatch: expected {self.n_predators}, got {a_opp.shape[1]}"
            )
        a_opp_flat = a_opp.reshape(a_opp.shape[0], -1)
        x = torch.cat([s, a_self, a_opp_flat], dim=-1)
        s_next_pred = self.net(x)
        return DynamicsOutput(s_next_pred=s_next_pred)
