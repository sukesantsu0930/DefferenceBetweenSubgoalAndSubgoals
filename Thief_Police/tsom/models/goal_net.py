import torch
import torch.nn as nn
import torch.nn.functional as F


class GoalInferenceNet(nn.Module):
    """
    RNN-based target-state inference network η_ϑ(τ_{0:t}) = ĉ_t.

    - Input trajectory τ_{0:t} is represented as a sequence of
        (s_0, a_opp_0), ..., (s_{t-1}, a_opp_{t-1})
      i.e., 過去の状態と相手の行動の軌跡のみを条件とする。
    - The label ĉ_t is the sampled target-state from rollout-based goal mixture
      (after sampling j ~ Categorical({w_j}), c_t = μ_j).

    This network consumes padded sequences of states and opponent actions
    and returns one target-state vector per sequence (using the last valid step).
    The target-state is in state space (goal_dim = state_dim).
    """

    def __init__(
        self,
        state_dim: int,
        opp_action_dim: int,
        goal_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.opp_action_dim = opp_action_dim
        self.input_dim = state_dim + opp_action_dim

        self.rnn = nn.GRU(
            input_size=self.input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, goal_dim)

    def forward(
        self,
        states: torch.Tensor,
        opp_actions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            states:      [B, T, state_dim]  padded with zeros on the left.
            opp_actions: [B, T] int64 opponent action indices (same padding scheme).
            lengths:     [B] valid sequence lengths (T' <= T) for each batch element.

        Returns:
            c_pred: [B, goal_dim] predicted target-state for each sequence (in state space).
        """
        if states.dim() != 3:
            raise ValueError(f"states must be [B, T, state_dim], got {states.shape}")
        if opp_actions.dim() != 2:
            raise ValueError(f"opp_actions must be [B, T], got {opp_actions.shape}")

        B, T, _ = states.shape
        if opp_actions.shape[0] != B or opp_actions.shape[1] != T:
            raise ValueError("states and opp_actions must have matching [B, T] dims")

        # One-hot encode opponent actions and concatenate with states along the feature axis.
        a_opp_oh = F.one_hot(
            opp_actions.long().clamp(min=0), num_classes=self.opp_action_dim
        ).float()  # [B, T, opp_action_dim]
        x = torch.cat([states, a_opp_oh], dim=-1)  # [B, T, input_dim]

        rnn_out, _ = self.rnn(x)  # [B, T, hidden_size]

        # Gather the output at the last valid time step for each sequence.
        lengths = lengths.long().clamp(min=1, max=T)  # [B]
        idx = (lengths - 1).view(B, 1, 1).expand(B, 1, rnn_out.size(-1))
        last_h = rnn_out.gather(dim=1, index=idx).squeeze(1)  # [B, hidden_size]

        return self.fc(last_h)
