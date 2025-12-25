"""
TSOM: Target-State Opponent Modeling framework for MPE Predator–Prey.

This package follows the architecture described in `architecture.txt`:

- Prey policy:           π_θ(a^self | s, c)
- Opponent policy model: π_φ^{opp}(a^opp | s)
- Dynamics model:        Γ_ζ(s, a^self, a^opp) -> s'
- AutoEncoder:           z = φ_α(s), ŝ = ψ_β(z)
- Latent target-state net: η_ϑ(s) = ĉ
"""

__all__ = ["envs", "models", "buffer", "algorithms", "train"]
