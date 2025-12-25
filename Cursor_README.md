## TSOM Predator–Prey Framework – Handover Notes

This repo implements **TSOM (Target-State Opponent Modeling)** on the OpenAI MPE
**Predator–Prey (simple_tag)** environment, based on the design in `architecture.txt`.

The key idea: the prey policy conditions on a **latent target-state vector** inferred
from rollout-based clustering in the AE latent space and a learned opponent model.

---

## Code Layout (TSOM)

- `tsom/`
  - `envs/predator_prey_env.py`
    - `OpenAIMPEPredatorPreyEnv` wraps `multiagent-particle-envs-master` `simple_tag`.
    - Uses **discrete integer actions** (`discrete_action_input=True`).
    - Exposes:
      - `n_state`, `n_action_prey`, `n_action_predator`, `n_predators`
      - `reset() -> s` (prey observation)
      - `step(a_self: int, a_opp: int) -> (s_next, r_self, done, info)`
  - `models/policy.py`
    - `PreyPolicy(state_dim, action_dim, goal_dim)` → Categorical over prey actions.
      - Input: `(s, c)` where `c` is latent target-state (AE latent dim).
      - Stores `state_dim`, `goal_dim`.
    - `OpponentPolicy(state_dim, action_dim)` → ν opponent policies `{π^{(i)}}`.
    - `OpponentPolicyModel(state_dim, action_dim)` → learned π_φ^{opp}(a^opp|s).
  - `models/dynamics.py`
    - `DynamicsModel(state_dim, self_action_dim, opp_action_dim)`:
      - Γ_ζ(s, a_self_onehot, a_opp_onehot) → s′
  - `models/autoencoder.py`
    - `StateAutoEncoder(state_dim, latent_dim)`:
      - z = φ_α(s), ŝ = ψ_β(z)
  - `models/goal_net.py`
    - `GoalInferenceNet(state_dim, goal_dim)`:
      - η_ϑ(s) = ĉ (regresses to rollout-based latent target-state).
  - `buffer/replay_buffer.py`
    - `ReplayBuffer(capacity)` storing
      - Phase1: (s, a_self, a_opp, s_next, r, done, c=None)
      - Phase2: (s, c, a_self, a_opp, s_next, r, done)
  - `algorithms/goal_inference.py`
    - `GoalInferenceConfig(rollout_depth, num_rollouts, n_self_actions, n_opp_actions)`
    - `rollout_based_goal_inference(...)`:
      - Roll out K trajectories in learned dynamics with random prey and π_φ^{opp}.
      - Encode final states via AE → latent Z.
      - HDBSCAN cluster; densest cluster mean is latent target-state c_t.
  - `algorithms/ppo.py`
    - Minimal PPO: `PPOConfig`, `PPOValueNet`, `PPOTrainer.update(policy, optimizer, batch)`.
  - `train/pretrain.py` (Phase 1)
    - `PretrainConfig(num_episodes, buffer_capacity, env_model_batch_size, device)`
    - `run_pretraining(env, prey_policy, opponents, opp_model, dynamics, autoencoder, cfg)`
      - On-policy PPO for:
        - prey (via `PreyPolicyZeroGoal` wrapper: c=0 during Phase1)
        - one sampled opponent π^{(i)} per episode
      - Stores all transitions in `ReplayBuffer D`.
      - Supervised updates each episode:
        - opponent model π_φ^{opp} via NLL on (s, a_opp)
        - dynamics Γ_ζ via MSE on s′
        - AE via reconstruction MSE on s
  - `train/proposed.py` (Phase 2 / TSOM)
    - `Phase2Config(...)` incl. PPO and rollout params.
    - `PreyPolicyWithGoalObs` wrapper: allows PPO to see `[s, c]` as a single obs.
    - `run_phase2(env, prey_policy, opponents, opp_model, dynamics, autoencoder, goal_net, cfg)`:
      - Opponents `{π^{(i)}}`, Γ_ζ, AE are **pretrained and fixed**.
      - At each step:
        1. Infer latent target-state c_t via `rollout_based_goal_inference`.
        2. Prey action: a_self ~ π_θ(s_t, c_t).
        3. Opponent action: a_opp ~ fixed π^{(i)}(s_t).
        4. Step env, store (s_t, c_t, a_self, a_opp, s_{t+1}, r_t) in D.
      - Periodically:
        - PPO update for prey on obs = [s, c].
        - Supervised update of π_φ^{opp}.
        - GoalNet regression η_ϑ(s) → c_t^{(R)} (MSE over rollout-based latent target-states).

---

## Entry Scripts

- `train_phase1.py`
  - Builds:
    - `OpenAIMPEPredatorPreyEnv`
    - `PreyPolicy(state_dim=env.n_state, action_dim=env.n_action_prey, goal_dim=latent_dim)`
    - ν `OpponentPolicy(state_dim=env.n_state, action_dim=env.n_action_predator)`
    - `OpponentPolicyModel`, `DynamicsModel`, `StateAutoEncoder`
  - Calls `run_pretraining(...)`.
  - Saves checkpoint to `checkpoints/phase1/latest/models.pt`:
    - `prey_policy`, list of `opponents`, `opp_model`, `dynamics`, `autoencoder`, and config dict.

- `train_phase2.py`
  - Loads Phase1 checkpoint (`--phase1_ckpt`, default `checkpoints/phase1/latest/models.pt`).
  - Reconstructs model architectures and loads weights.
  - Creates fresh `GoalInferenceNet`.
  - Runs `run_phase2(...)` with its own `Phase2Config`.

### Typical usage

```bash
# Phase 1 (pretraining)
python train_phase1.py --num_episodes 10000 --device cuda

# Phase 2 (TSOM)
python train_phase2.py --num_episodes 5000 --device cuda
```

You can adjust latent dimension (shared between AE and target-state c), number of opponents,
and rollout parameters via the CLI flags in the two scripts.

---

## External Dependencies & Env Notes

- `requirements.txt` (high level):
  - `torch`, `numpy`, `gymnasium` (not strictly used now), `pettingzoo` (no longer required),
  - `hdbscan`, `tqdm`.
- `multiagent-particle-envs-master/` (local copy) is used directly:
  - `tsom.envs.predator_prey_env` adds this directory to `sys.path` and imports `make_env`.
  - `simple_tag` scenario is assumed.

When containerizing with Docker, make sure:

- The working directory contains both this repo and `multiagent-particle-envs-master/`.
- Python path allows `tsom` and `multiagent-particle-envs-master` to be importable.
- `torch` build matches the GPU/CUDA configuration if you use `--device cuda`.

---

## Things to Watch Out For

- **PPO is on-policy**: `PPOTrainer` expects sequential trajectories (T × state_dim) per episode.
  - Phase 1 / Phase 2 implementations respect this (episode-level trajectories, not random replay).
- **Action representation**:
  - Environment expects **int actions** thanks to `discrete_action_input=True`.
  - Dynamics and opponent model use **one-hot actions** derived from those ints.
- **Goal / target-state**:
  - Vector `c` is the **mean latent vector** of the densest HDBSCAN cluster in AE space, not a class ID.
  - GoalNet is trained with MSE to regress η_ϑ(s) → c^{(R)}.

If you see runtime errors, they are most likely to come from:

- Shape mismatches (e.g., wrong number of action classes in one-hot),
- CUDA vs CPU tensor device mismatches,
- Missing `multiagent-particle-envs-master` on `sys.path`.

---

## Renaming History (for context)

- Original working package name was `mpe_mbom/` (MBOM-style architecture).
- It was renamed/refactored into `tsom/` to avoid confusion with the original MBOM method.
- Any remaining references to `mpe_mbom` or `TSO/` are legacy and should be considered dead code;
  `tsom/` is the canonical implementation.


