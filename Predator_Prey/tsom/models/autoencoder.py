from dataclasses import dataclass

import torch
import torch.nn as nn

from .policy import mlp


@dataclass
class AEOutput:
    z: torch.Tensor
    s_recon: torch.Tensor


class StateAutoEncoder(nn.Module):
    """
    AutoEncoder (φ_α, ψ_β):
        z = φ_α(s)
        ŝ = ψ_β(z)

    Trained with:
        L_AE(α,β) = E_s[ || s − ŝ ||^2 ]

    Default hidden_dims are set to (64, 32) so that
    the encoder/decoder MLP roughly match MBOM's
    Table 3 setting MLP[64,32].
    """

    def __init__(self, state_dim: int, latent_dim: int, hidden_dims=(64, 32)):
        super().__init__()
        self.encoder = mlp(state_dim, latent_dim, hidden_dims=hidden_dims)
        self.decoder = mlp(latent_dim, state_dim, hidden_dims=hidden_dims)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, s: torch.Tensor) -> AEOutput:
        z = self.encode(s)
        s_recon = self.decode(z)
        return AEOutput(z=z, s_recon=s_recon)
